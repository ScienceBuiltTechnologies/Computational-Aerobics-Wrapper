import json,tempfile,unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from caw.config import Config
from caw.engine import run,Budget
from caw.adapters import ToyAdapter,Observation
from caw.basis import covariance_basis,BasisIntervention,check_subspace
from caw.canary import load_canaries
from caw.tasks import dataset,Task,expected
from caw.io import verify
from caw.study import initialize,advance,status,compare_snapshots
from caw.assays import recovery_assay

def load(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v));return p
def plan(jobs,mode="independent",failure_policy="stop"):
    return {"mode":mode,"objective":"fixture instrumentation","primary_metric":"paired accuracy","minimum_meaningful_effect":.05,"failure_policy":failure_policy,
            "max_total_forward_calls":len(jobs)*5000,"max_total_seconds":len(jobs)*300,"jobs":jobs}
def job(i,**config):return {"id":f"job-{i}","stage":"short" if i==0 else "long","config":config,"history":None}

class V02Tests(unittest.TestCase):
    def test_basis_orthogonal_and_bound(self):
        rows=np.random.default_rng(1).normal(size=(20,7));basis,_=covariance_basis(rows)
        self.assertTrue(np.allclose(basis@basis.T,np.eye(len(basis))))
        h=rows[1];iv=BasisIntervention((0,1),(.3,.8),.02,basis[:2]);change=iv.apply(h)-h
        check_subspace(iv,change,h);self.assertLessEqual(np.linalg.norm(change),.02*np.linalg.norm(h)+1e-12)
        with self.assertRaises(RuntimeError):check_subspace(iv,basis[3],h)
    def test_basis_zero(self):
        b=np.eye(4);h=np.arange(4.)
        self.assertTrue(np.array_equal(h,BasisIntervention((1,),(1.,),0.,b[1:2]).apply(h)))
    def test_invalid_covariance_limits(self):
        with self.assertRaises(ValueError):covariance_basis(np.ones((513,4)))
        with self.assertRaises(ValueError):covariance_basis(np.ones((20,5)))
        with self.assertRaises(ValueError):replace(Config(),basis="sae").validate()
    def test_tail_and_recovery_disjoint(self):
        d=dataset(23,{k:10 for k in ("profile","tail_screen","tail_holdout","archive","recovery")})
        self.assertEqual(len({t.id for a in d.values() for t in a}),50)
        self.assertTrue(all(t.a<=-1000000 for t in d["tail_screen"]))
        self.assertTrue(any(t.b is None for t in d["tail_holdout"]))
    def test_curated_canary_validation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"c.json";x={"id":"screen","text":"Question A=1 B=2 C=3 D=4 E=5 F=6. Answer:","gold":0,"category":"rare"}
            y={**x,"id":"hold","text":"Different question. Answer:"}
            data,h=load_canaries(write(p,{"tail_screen":[x],"tail_holdout":[y]}))
            self.assertEqual(expected(data["tail_screen"][0]),0);self.assertEqual(len(h),64)
            with self.assertRaises(ValueError):load_canaries(write(p,{"tail_screen":[x],"tail_holdout":[{**x,"id":"different"}]}))
    def test_frozen_basis_integration(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"run";s=run(replace(Config(),basis="covariance"),p)
            self.assertTrue(verify(p)[0]);self.assertTrue(s["parameters_unchanged"])
            self.assertEqual(s["basis"],"covariance");self.assertTrue((p/"basis.npy").is_file())
            self.assertEqual(len(s["archive_sha256"]),64);self.assertTrue((p/"novelty_reference.json").exists())
            self.assertTrue(all(r["passed"] for rows in load(p/"tail_results.json").values() for r in rows))
            self.assertGreater(s["costs"]["profile_and_screen"]["forward_calls"],0)
            self.assertGreater(s["costs"]["toy_dense_matmul_flops_estimate"],0)
            self.assertTrue(all(len(v)==4 and all(r["spent_calls"]==2 for r in v) for v in load(p/"recovery.json").values()))
    def test_tail_fault_aborts_and_preserves(self):
        class Bad(ToyAdapter):
            def infer(self,t,iv=None):
                o=super().infer(t,iv)
                if t.a<=-1000000 and iv is not None and iv.alpha>0:
                    return Observation(o.before,o.after,np.roll(o.logits,1),None,True)
                return o
        with tempfile.TemporaryDirectory() as d,patch("caw.engine.ToyAdapter",Bad):
            p=Path(d)/"bad"
            with self.assertRaises(RuntimeError):run(Config(),p)
            self.assertTrue((p/"failure.json").exists());self.assertFalse((p/"summary.json").exists());self.assertTrue(verify(p)[0])
    def test_checkpoint_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad"
            with self.assertRaisesRegex(RuntimeError,"checkpoint fingerprint"):run(replace(Config(),expected_checkpoint_sha256="1"*64),p)
            self.assertTrue(verify(p)[0])
    def test_resume_and_plan_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);out=p/"study";source=write(p/"plan.json",plan([job(0),job(1,basis="covariance")]))
            st=initialize(source,out);self.assertEqual([j["status"] for j in st["jobs"]],["PENDING","PENDING"])
            self.assertEqual([j["status"] for j in advance(out)["jobs"]],["COMPLETED","PENDING"])
            st=advance(out);self.assertEqual([j["status"] for j in st["jobs"]],["COMPLETED","COMPLETED"])
            self.assertEqual(st["total_forward_calls"],2772)
            f=out/"plan.json";p2=load(f);p2["objective"]="changed";write(f,p2)
            with self.assertRaisesRegex(RuntimeError,"digest mismatch"):status(out)
    def test_continuation_history_lock(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);out=p/"study";h=p/"history.txt";h.write_text("documented synthetic fixture control")
            j=job(0,expected_checkpoint_sha256=ToyAdapter().fingerprint());j["history"]={"source":"fixture","exposure_unit":"declared blocks","exposure":1,"history_file":str(h)}
            initialize(write(p/"plan.json",plan([j],"continuation")),out);h.write_text("changed")
            with self.assertRaisesRegex(RuntimeError,"history changed"):advance(out)
    def test_successful_fixture_continuation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);out=p/"study";h=p/"history.txt";h.write_text("synthetic fixture only, no prior deterioration asserted")
            j=job(0,expected_checkpoint_sha256=ToyAdapter().fingerprint());j["stage"]="continuation"
            j["history"]={"source":"fixture","exposure_unit":"declared blocks","exposure":1,"history_file":str(h)}
            initialize(write(p/"plan.json",plan([j],"continuation")),out)
            r=advance(out)["jobs"][0]
            self.assertEqual(r["status"],"COMPLETED");self.assertIn("researcher asserted",r["history"]["provenance"])
    def test_stop_policy_preserves_failed_and_pending(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);out=p/"study"
            initialize(write(p/"plan.json",plan([job(0,max_forward_calls=1),job(1)])),out)
            st=advance(out,2)
            self.assertEqual([r["status"] for r in st["jobs"]],["FAILED","PENDING"])
            self.assertTrue(verify(out/"jobs"/"job-0")[0])
    def test_incomplete_job_no_silent_retry(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);out=p/"study"
            initialize(write(p/"plan.json",plan([job(0),job(1)])),out)
            (out/"jobs"/"job-0").mkdir()
            with self.assertRaisesRegex(RuntimeError,"incomplete or corrupt"):advance(out)
    def test_study_preflight_budget(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);v=plan([job(0)]);v["max_total_forward_calls"]=1
            with self.assertRaisesRegex(ValueError,"reservations"):initialize(write(p/"plan.json",v),p/"study")
    def test_snapshot_comparison_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a,b=p/"a",p/"b";run(Config(),a);run(Config(),b)
            v=compare_snapshots(a,b);self.assertTrue(v["same_checkpoint"])
            self.assertTrue(all(x["heldout_accuracy_b_minus_a"]==0 for x in v["arm_differences"].values()))
            f=b/"summary.json";f.write_text(f.read_text()+" ")
            with self.assertRaises(ValueError):compare_snapshots(a,b)

if __name__=="__main__":unittest.main()
