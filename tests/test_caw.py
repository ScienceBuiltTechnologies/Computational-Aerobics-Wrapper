import json
import tempfile
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from caw.adapters import ToyAdapter,Observation
from caw.config import Config
from caw.engine import Budget,chosen_intervention,run,same,utilization
from caw.io import verify
from caw.mathops import Intervention,probs,finite_vector,effective_rank,linear_cka
from caw.qualify import qualify
from caw.scheduler import schedule
from caw.tasks import dataset,Task,expected

class UnitTests(unittest.TestCase):
    def test_config_default(self):
        Config().validate()
    def test_reject_nonfinite(self):
        for a in (float("inf"),float("nan"),-.001,.021):
            with self.assertRaises(ValueError):replace(Config(),alpha=a).validate()
    def test_reject_bool_int(self):
        with self.assertRaises(ValueError):replace(Config(),seed=True).validate()
    def test_unknown_key(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.json";p.write_text('{"train":true}')
            with self.assertRaises(ValueError):Config.load(str(p))
    def test_reject_hf_bad_path_without_download(self):
        with self.assertRaises(ValueError):replace(Config(),adapter="hf",model_dir="nonexistent-checkpoint",layer_path="model.layers.0").validate()
    def test_schedule_deterministic_and_bounded(self):
        c=Config();p=schedule(c)
        self.assertEqual(p,schedule(c));self.assertEqual(p,[5,11,16,21])
        self.assertLessEqual(p[-1],c.workload_blocks);self.assertLessEqual(len(p),c.max_sessions)
        self.assertEqual(sorted(set(p)),p)
    def test_disjoint_task_roles(self):
        sizes={"profile":20,"calibration":20,"workload":20,"exercise":20,"evaluation":20}
        a=dataset(1,sizes);b=dataset(1,sizes)
        self.assertEqual(a,b)
        ids=[t.id for x in a.values() for t in x]
        self.assertEqual(len(ids),len(set(ids)))
    def test_verifier(self):
        self.assertEqual(expected(Task("sum",4,8)),2)
        self.assertEqual(expected(Task("diff",2,4)),3)
        self.assertEqual(expected(Task("product",-3,2)),4)
        self.assertEqual(expected(Task("sum",2,None)),5)
    def test_bounded_non_destructive_perturbation(self):
        x=np.array([1.,2.,3.,4.]);x0=x.copy();iv=Intervention((1,3),(.5,-2.),.02)
        y=iv.apply(x)
        self.assertTrue(np.array_equal(x,x0));self.assertNotEqual(y[1],x[1])
        self.assertEqual(y[0],x[0]); self.assertEqual(y[2],x[2])
        self.assertLessEqual(np.linalg.norm(y-x),.02*np.linalg.norm(x)+1e-12)
    def test_reject_invalid_subspace(self):
        for idx,z,a in [((0,0),(1.,1.),.01),((8,),(1.,),.01),((0,),(1.,),.03),((0,),(float("nan"),),.01)]:
            with self.assertRaises((ValueError,RuntimeError)):Intervention(idx,z,a).apply(np.ones(3))
    def test_zero_exact(self):
        x=np.array([1.,2.,3.]);y=Intervention((0,1),(1.,2.),0.).apply(x)
        self.assertTrue(np.array_equal(x,y))
    def test_nonfinite_detected(self):
        with self.assertRaises(RuntimeError):finite_vector([1,np.nan])
    def test_utilization_common_threshold(self):
        a=np.column_stack([np.tile([-2.,2.],8),np.zeros(16)])
        scores,means,gaps,t=utilization(a,.5)
        self.assertEqual(scores.tolist(),[1.,0.]);self.assertGreater(t,0)
    def test_metrics_similarity(self):
        a=[[1.,0.],[0.,1.],[1.,1.]]
        self.assertAlmostEqual(linear_cka(a,a),1)
        self.assertGreater(effective_rank(a),1)
    def test_ternary_unresolved(self):
        logits=[3,0,0,0,0,0]
        q=qualify(Task("sum",2,None),logits,logits)
        self.assertEqual(q["qualification"]["truth"]["q"],0)
        self.assertEqual(q["qualification"]["novelty"]["q"],-1)
    def test_truth_relevance_independent(self):
        # coherent valid option, factually wrong
        q=qualify(Task("sum",2,2),[4,0,0,0,0,0],[0,0,0,0,4,0])
        self.assertEqual(q["qualification"]["coherence"]["q"],1)
        self.assertEqual(q["qualification"]["truth"]["q"],-1)
        self.assertEqual(q["qualification"]["novelty"]["q"],1)
    def test_novel_correct_scoped(self):
        q=qualify(Task("sum",2,2),[0,0,0,0,4,0],[4,0,0,0,0,0])
        self.assertTrue(q["verified_new_relative_to_pair"])
        self.assertAlmostEqual(sum(q["conditional_option_probabilities"]),1.)
    def test_toy_frozen(self):
        model=ToyAdapter();t=Task("sum",4,7);before=model.fingerprint()
        a=model.infer(t);b=model.infer(t,Intervention((0,1),(1.,-1.),.01))
        self.assertTrue(np.array_equal(a.before,b.before));self.assertGreater(np.linalg.norm(b.after-b.before),0.)
        self.assertTrue(same(a,model.infer(t)));self.assertEqual(before,model.fingerprint())
        with self.assertRaises(ValueError):model.w1[0,0]=7
    def test_rng_matched(self):
        c=Config();pool=list(range(20));target=list(range(5))
        a,_=chosen_intervention(c,pool,target,"C_uniform",2,4)
        b,_=chosen_intervention(c,pool,target,"D_targeted",2,4)
        m,_=chosen_intervention(c,pool,target,"D_massed",2,4)
        z,_=chosen_intervention(c,pool,target,"Z_zero",2,4)
        self.assertEqual(a.z,b.z);self.assertEqual(b,m);self.assertEqual(b.indices,z.indices)
        self.assertEqual(z.alpha,0)
    def test_budget(self):
        c=replace(Config(),max_forward_calls=1);b=Budget(c);m=ToyAdapter();t=Task("sum",1,3)
        b.infer(m,t)
        with self.assertRaises(RuntimeError):b.infer(m,t)
    def test_budget_detects_outside_subspace(self):
        class Misbehaving:
            def infer(self,t,iv):return Observation(np.array([1.,1.]),np.array([1.,1.00001]),np.ones(6),None,True)
        with self.assertRaisesRegex(RuntimeError,"out-of-subspace"):
            Budget(Config()).infer(Misbehaving(),Task("sum",1,3),Intervention((0,),(1.,),.02))
    def test_observation_nonfinite(self):
        class Misbehaving:
            def infer(self,t,iv):return Observation(np.array([np.nan]),np.array([np.nan]),np.ones(6),None,False)
        with self.assertRaises(RuntimeError):Budget(Config()).infer(Misbehaving(),Task("sum",1,3))

class IntegrationTests(unittest.TestCase):
    def test_full_experiment_and_control_matching(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"run"
            s=run(Config(),out)
            self.assertTrue(s["parameters_unchanged"]); self.assertTrue(verify(out)[0])
            self.assertEqual(s["forward_calls"],1386)
            self.assertTrue(all(a["reset_match"] for a in s["arms"].values()))
            records=[json.loads(l) for l in (out/"events.jsonl").read_text().splitlines()]
            rows={arm:sorted([r for r in records if r["kind"]=="exercise" and r["arm"]==arm],
                            key=lambda r:(r["session"],r["trial"])) for arm in s["arms"]}
            for a,b in zip(rows["C_uniform"],rows["D_targeted"]):
                self.assertEqual(a["task_id"],b["task_id"]); self.assertEqual(a["baseline_logits"],b["baseline_logits"])
                self.assertEqual(a["projected_random_vector"],b["projected_random_vector"])
                self.assertAlmostEqual(a["delta_norm"],b["delta_norm"],places=12)
            for a,b in zip(rows["D_targeted"],rows["D_massed"]):
                self.assertEqual(a["logits"],b["logits"]);self.assertEqual(a["selected_coordinates"],b["selected_coordinates"])
            for a,b in zip(rows["Z_zero"],rows["B_prompt"]):self.assertEqual(a["logits"],b["logits"])
            self.assertGreater(s["arms"]["D_targeted"]["max_relative_delta"],0)
            with self.assertRaises(FileExistsError):run(Config(),out)
            p=out/"trials.csv";p.write_text(p.read_text()+"tamper")
            self.assertFalse(verify(out)[0])
    def test_failed_preflight_is_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"failure"
            with self.assertRaises(ValueError):run(replace(Config(),max_forward_calls=1),out)
            self.assertTrue((out/"failure.json").is_file())
            self.assertFalse((out/"summary.json").is_file());self.assertTrue(verify(out)[0])
    def test_parameter_change_fails(self):
        class Bad(ToyAdapter):
            def __init__(self):super().__init__();self.hash_calls=0
            def fingerprint(self):
                self.hash_calls+=1
                return "changed" if self.hash_calls>=3 else super().fingerprint()
        with tempfile.TemporaryDirectory() as d,patch("caw.engine.ToyAdapter",Bad):
            out=Path(d)/"fail"
            with self.assertRaisesRegex(RuntimeError,"fingerprint changed"):run(Config(),out)
            self.assertTrue((out/"failure.json").exists());self.assertFalse((out/"summary.json").exists())
    def test_repeat_determinism(self):
        with tempfile.TemporaryDirectory() as d:
            a=run(Config(),Path(d)/"a");b=run(Config(),Path(d)/"b")
            self.assertEqual(a["arms"],b["arms"]);self.assertEqual(a["descriptive_contrasts"],b["descriptive_contrasts"])
            self.assertEqual((Path(d)/"a"/"trials.csv").read_bytes(),(Path(d)/"b"/"trials.csv").read_bytes())
    def test_activation_capture(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"capture";s=run(replace(Config(),capture_activations=True),out)
            rows=[json.loads(l) for l in (out/"events.jsonl").read_text().splitlines()]
            exercise=next(r for r in rows if r["kind"]=="exercise")
            self.assertEqual(len(exercise["activation_before"]),88)
            self.assertEqual(len(exercise["activation_after"]),88)

if __name__=="__main__":unittest.main()
