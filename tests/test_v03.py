"""Additional v0.3 contract tests. No real torch model is used."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from caw import adjudicator
from caw.adjudicator_worker import adjudicate
from caw.adapters import Observation
from caw.config import Config
from caw.engine import run
from caw.integrity import EXACT, ComparisonPolicy, calibrate, HookManager
from caw.io import verify
from caw.state_fork import StateStore, RetentionPolicy, DISCARD
from caw.tasks import Task
from caw.qualify import qualify, qualify_from_receipts

def obs(d=0.,choice=0,token=12,active=False):
    v=np.array([1.+d,2.]); l=np.zeros(6);l[choice]=1.
    return Observation(v,v.copy(),l,token,active)

class IntegrityTests(unittest.TestCase):
    def test_exact_rejects_tiny_error(self):
        self.assertFalse(EXACT.matches(obs(),obs(1e-12)))
    def test_calibration_locks_observed_error(self):
        groups=[("p1",[obs(),obs(1e-6),obs(-1e-6)]),("p2",[obs(),obs(),obs()])]
        p,r=calibrate(groups,ceiling=1e-5,multiplier=2.)
        self.assertGreater(p.before,0);self.assertEqual(p.logits,0)
        self.assertTrue(p.matches(obs(),obs(1e-6)))
        self.assertFalse(p.matches(obs(),obs(.001)))
        self.assertEqual(len(r["pairs"]),6)
    def test_reject_unstable_choices(self):
        with self.assertRaisesRegex(RuntimeError,"choice"):
            calibrate([("x",[obs(),obs(choice=1),obs()]),("y",[obs()]*3)],ceiling=.001,multiplier=1)
    def test_reject_exceed_ceiling(self):
        with self.assertRaisesRegex(RuntimeError,"ceiling"):
            calibrate([("x",[obs(),obs(.01),obs()]),("y",[obs()]*3)],ceiling=1e-5,multiplier=2)
    def test_reject_active_calibration(self):
        with self.assertRaisesRegex(RuntimeError,"unperturbed"):
            calibrate([("x",[obs(active=True)]*3),("y",[obs()]*3)],ceiling=1e-5,multiplier=1)
    def test_token_and_choice_exact(self):
        p=ComparisonPolicy(.001,.001,.001)
        self.assertFalse(p.matches(obs(),obs(token=13)))
        self.assertFalse(p.matches(obs(),obs(choice=1)))
    def test_reject_nonfinite(self):
        v=np.array([np.nan,1.])
        with self.assertRaises(RuntimeError):EXACT.matches(Observation(v,v,np.ones(6),1,False),Observation(v,v,np.ones(6),1,False))

class FakeLayer:
    def __init__(self):self._forward_hooks={};self.counter=0;self.leak=False
    def register_forward_hook(self,fn):
        self.counter+=1;self._forward_hooks[self.counter]=fn
        layer=self
        class Handle:
            def __init__(self,i):self.id=i
            def remove(self):
                if not layer.leak:layer._forward_hooks.pop(self.id,None)
        return Handle(self.counter)

class HookTests(unittest.TestCase):
    def test_cleanup_success_and_exception(self):
        l=FakeLayer();existing=lambda:None;l._forward_hooks[0]=existing;mgr=HookManager(l)
        with mgr.guard():
            with mgr.temporary(lambda:None):self.assertEqual(len(l._forward_hooks),2)
        self.assertEqual(l._forward_hooks,{0:existing})
        with self.assertRaisesRegex(ValueError,"injected"):
            with mgr.guard():
                with mgr.temporary(lambda:None):raise ValueError("injected")
        self.assertEqual(l._forward_hooks,{0:existing});self.assertFalse(mgr.poisoned)
    def test_leak_poison(self):
        l=FakeLayer();l.leak=True;mgr=HookManager(l)
        with self.assertRaisesRegex(RuntimeError,"did not restore"):
            with mgr.guard():
                with mgr.temporary(lambda:None):pass
        self.assertTrue(mgr.poisoned)
        with self.assertRaisesRegex(RuntimeError,"poisoned"):
            with mgr.guard():pass
    def test_concurrent_guard(self):
        mgr=HookManager(FakeLayer());errors=[]
        def other():
            try:
                with mgr.guard():pass
            except RuntimeError as e:errors.append(str(e))
        with mgr.guard():
            t=threading.Thread(target=other);t.start();t.join()
        self.assertEqual(errors,["concurrent inference forbidden"])
    def test_no_hook_without_guard(self):
        with self.assertRaisesRegex(RuntimeError,"exclusive"):
            with HookManager(FakeLayer()).temporary(lambda:None):pass
    def test_foreign_registry_change_detected(self):
        l=FakeLayer();mgr=HookManager(l)
        with self.assertRaisesRegex(RuntimeError,"did not restore"):
            with mgr.guard():
                with mgr.temporary(lambda:None):l._forward_hooks[99]=lambda:None
        self.assertTrue(mgr.poisoned);self.assertIn(99,l._forward_hooks)

class ForkTests(unittest.TestCase):
    def store(self):return StateStore({"memory":[1],"scratch":[]})
    def policy(self):return RetentionPolicy("explicit-retention",("memory",))
    def test_discard_and_no_alias(self):
        store=self.store();initial=store.snapshot()
        with store.fork() as b:
            x=b.read();x["memory"].append(2);self.assertEqual(b.read()["memory"],[1])
            b.set("memory",[2]);self.assertEqual(store.snapshot(),initial)
        self.assertEqual(store.snapshot(),initial);self.assertEqual(b.receipt()["outcome"],"DISCARDED")
        with self.assertRaises(RuntimeError):b.read()
    def test_selective_commit(self):
        store=self.store()
        with store.fork(self.policy()) as b:
            b.set("memory",[2]);b.set("scratch",["not retained"]);b.commit(("memory",))
            self.assertEqual(store.snapshot().read(),{"memory":[1],"scratch":[]})
        self.assertEqual(store.snapshot().read(),{"memory":[2],"scratch":[]})
        self.assertEqual(b.receipt()["committed_keys"],["memory"])
    def test_unapproved_commit(self):
        store=self.store();initial=store.snapshot()
        with self.assertRaisesRegex(RuntimeError,"not authorized"):
            with store.fork(DISCARD) as b:b.set("memory",[3]);b.commit(("memory",))
        self.assertEqual(store.snapshot(),initial)
    def test_outside_allowlist(self):
        store=self.store()
        with self.assertRaisesRegex(ValueError,"allowlist"):
            with store.fork(self.policy()) as b:b.commit(("scratch",))
        self.assertEqual(store.snapshot().revision,0)
    def test_exception_after_staged_commit_discards(self):
        store=self.store()
        with self.assertRaises(ValueError):
            with store.fork(self.policy()) as b:b.set("memory",[4]);b.commit(("memory",));raise ValueError("failure")
        self.assertEqual(store.snapshot().read()["memory"],[1]);self.assertEqual(b.outcome,"DISCARDED")
    def test_stale_branch_cannot_overwrite(self):
        store=self.store();old=store.fork(self.policy())
        with store.fork(self.policy()) as b:b.set("memory",[2]);b.commit(("memory",))
        with self.assertRaisesRegex(RuntimeError,"stale"):
            with old as b:b.set("memory",[3]);b.commit(("memory",))
        self.assertEqual(store.snapshot().read()["memory"],[2]);self.assertEqual(old.outcome,"DISCARDED")
    def test_bounded_schema(self):
        store=self.store()
        with store.fork() as b:
            for value in (float("nan"),object(),"x"*70000):
                with self.assertRaises(ValueError):b.set("memory",value)
            with self.assertRaises(ValueError):b.set("unknown",1)
        with self.assertRaises(ValueError):store.fork(RetentionPolicy("explicit-retention",("unknown",)))
    def test_staged_commit_cannot_modify(self):
        with self.store().fork(self.policy()) as b:
            b.commit(("memory",))
            with self.assertRaises(RuntimeError):b.set("memory",[7])

class BlindTests(unittest.TestCase):
    def test_separate_worker_and_three_truth_values(self):
        pairs=[(Task("sum",2,2),4,0),(Task("sum",2,None),5,0),(Task("diff",2,4),3,3)]
        packet,mapping=adjudicator.prepare(pairs)
        self.assertTrue(all(set(x)=={"id","task","candidate"} and set(x["task"])=={"op","a","b"} for x in packet["items"]))
        self.assertEqual(len({r["id"] for r in packet["items"]}),6)
        response,receipts,_=adjudicator.execute(packet,expected_worker_sha=adjudicator.worker_sha256())
        self.assertEqual([receipts[c]["truth"] for b,c in mapping],[-1,0,1])
        self.assertEqual([receipts[b]["truth"] for b,c in mapping],[1,1,1])
    def test_reject_unblinding_fields(self):
        packet,_=adjudicator.prepare([(Task("sum",2,2),4,0)])
        packet["items"][0]["alpha"]=.02
        with self.assertRaises(ValueError):adjudicate(packet)
        with self.assertRaisesRegex(RuntimeError,"failed"):adjudicator.execute(packet)
    def test_reject_missing_duplicate_receipt(self):
        packet,_=adjudicator.prepare([(Task("sum",2,2),4,0)])
        response=adjudicate(packet);response["receipts"][1]=response["receipts"][0]
        with self.assertRaises(RuntimeError):adjudicator.validate(packet,response)
    def test_compare_with_legacy_scoped_arithmetic(self):
        t=Task("sum",2,2);p=np.array([4,0,0,0,0,0]);q=np.array([0,0,0,0,4,0])
        packet,m=adjudicator.prepare([(t,4,0)])
        _,rs,_=adjudicator.execute(packet)
        b,c=m[0];self.assertEqual(qualify_from_receipts(t,p,q,rs[c],rs[b]),qualify(t,p,q))
    def test_reject_worker_digest_mismatch(self):
        packet,_=adjudicator.prepare([(Task("sum",2,2),4,0)])
        with self.assertRaisesRegex(RuntimeError,"changed"):adjudicator.execute(packet,expected_worker_sha="0"*64)
    def test_worker_timeout(self):
        import subprocess
        packet,_=adjudicator.prepare([(Task("sum",2,2),4,0)])
        with patch("caw.adjudicator.subprocess.run",side_effect=subprocess.TimeoutExpired("worker",1)):
            with self.assertRaises(subprocess.TimeoutExpired):adjudicator.execute(packet,timeout_seconds=1.)

class IntegrationTests(unittest.TestCase):
    def tiny(self):
        return replace(Config(),workload_blocks=4,interval_blocks=2,max_sessions=2,exercise_per_session=2)
    def test_blind_batch_order_and_discard_receipts(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"run";s=run(self.tiny(),p)
            ev=[json.loads(line) for line in (p/"events.jsonl").read_text().splitlines()]
            pending=None;receipt=None;joined=set();count=0
            for e in ev:
                if e["kind"]=="blind_request":
                    pending=e["packet"];self.assertEqual(e["sha256"],adjudicator.digest(pending));receipt=None;joined=set()
                elif e["kind"]=="blind_receipt":
                    self.assertIsNotNone(pending);self.assertEqual(e["sha256"],adjudicator.digest(e["response"]))
                    receipt=adjudicator.validate(pending,e["response"])
                elif e["kind"]=="blind_join":
                    self.assertIsNotNone(receipt)
                    for ident in (e["candidate_id"],e["baseline_id"]):
                        self.assertIn(ident,receipt);self.assertNotIn(ident,joined);joined.add(ident)
                elif e["kind"]=="state_fork":
                    self.assertEqual(e["base_sha256"],e["result_sha256"]);self.assertEqual(e["outcome"],"DISCARDED")
                    self.assertEqual(joined,set(receipt));count+=1
            self.assertEqual(count,s["state_fork_discard_receipts"])
            self.assertEqual(s["costs"]["blind_adjudication"]["batches"],count)
            self.assertEqual(s["integrity_thresholds"],EXACT.as_dict());self.assertTrue(verify(p)[0])
    def test_failed_worker_preserves_raw_and_discards(self):
        with tempfile.TemporaryDirectory() as d,patch("caw.engine.adjudicator.execute",side_effect=RuntimeError("worker fault")):
            p=Path(d)/"failed"
            with self.assertRaisesRegex(RuntimeError,"worker fault"):run(self.tiny(),p)
            ev=[json.loads(line) for line in (p/"events.jsonl").read_text().splitlines()]
            self.assertTrue(any(e["kind"]=="exercise_raw" for e in ev))
            self.assertTrue(any(e["kind"]=="state_fork" and e["outcome"]=="DISCARDED" for e in ev))
            self.assertFalse((p/"summary.json").exists());self.assertTrue(verify(p)[0])

if __name__=="__main__":unittest.main()
