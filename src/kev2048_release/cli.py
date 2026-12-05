"""Clone-and-run entry point; no native dependency needed for rules/data smoke."""
import argparse, json, os
from pathlib import Path
from . import data

def cli_parser():
    p=argparse.ArgumentParser(description=__doc__)
    cmds=p.add_subparsers(dest="command",required=True)
    s=cmds.add_parser("verify-data",help="No-model fixture digest/rules/split verification")
    s.add_argument("--data",type=Path,default=Path("data/stock_scale"))
    s=cmds.add_parser("fetch-assets",help="Fetch public pinned model files outside Git")
    s.add_argument("--out",type=Path,required=True)
    s=cmds.add_parser("experiment",help="Verified prepared-data head training with early stopping")
    s.add_argument("--config",type=Path,required=True)
    s.add_argument("--out",type=Path,required=True)
    s.add_argument("--resume",action="store_true",help="Resume an identical experiment explicitly")
    s=cmds.add_parser("improve",help="Diagnose, train and screen one new Kev candidate")
    s.add_argument("--config",type=Path,required=True)
    s.add_argument("--out",type=Path,required=True)
    s.add_argument("--resume",action="store_true",help="Resume an identical improvement run explicitly")
    s=cmds.add_parser("correction",help="Collect current-policy training boards and run a matched head comparison")
    s.add_argument("--config",type=Path,required=True)
    s.add_argument("--out",type=Path,required=True)
    s.add_argument("--resume",action="store_true",help="Resume an identical correction experiment explicitly")
    for command,description in (("round6-b18","Export the archived B18 head and run its staged development games"),
                                ("round6-order","Train the matched action-order comparison and select the development incumbent")):
        s=cmds.add_parser(command,help=description)
        s.add_argument("--config",type=Path,required=True)
        s.add_argument("--out",type=Path,required=True)
        s.add_argument("--resume",action="store_true")
        if command=="round6-order":
            s.add_argument("--b18-run",type=Path,required=True,help="Completed B18 development comparison")
    s=cmds.add_parser("round7-scale",help="Train five nested board counts and measure paired reach-rate growth")
    s.add_argument("--config",type=Path,required=True)
    s.add_argument("--out",type=Path,required=True)
    s.add_argument("--resume",action="store_true")
    s=cmds.add_parser("evaluate-gameplay",help="Paired reserved development games for the selected heads and official baseline")
    s.add_argument("--config",type=Path,required=True)
    s.add_argument("--out",type=Path,required=True)
    source=s.add_mutually_exclusive_group()
    source.add_argument("--resume",action="store_true")
    source.add_argument("--baseline-from",type=Path,help="Require a verified official baseline from this completed run")
    source.add_argument("--fresh-baseline",action="store_true",help="Evaluate the official baseline even if a compatible run exists")
    s.add_argument("--seconds",type=int,help="Operational wall-clock limit; does not change seed/model identity")
    s=cmds.add_parser("evaluate-staged-gameplay",help="Screen one new checkpoint on 30 reserved seeds, expanding to 100 only on improvement")
    s.add_argument("--config",type=Path,required=True)
    s.add_argument("--out",type=Path,required=True)
    s.add_argument("--resume",action="store_true")
    s.add_argument("--seconds",type=int,help="Operational wall-clock limit; preserves the staged gate and seeds")
    for c in ("train","play"):
        s=cmds.add_parser(c)
        s.add_argument("--base",type=Path,required=True)
        s.add_argument("--checkpoint",type=Path,required=True)
        s.add_argument("--out",type=Path,required=True,help="New output directory; will not overwrite")
        s.add_argument("--device",choices=("cpu","cuda","mps"),default="cpu")
        s.add_argument("--threads",type=int,default=2)
        if c=="train":
            s.add_argument("--data",type=Path,default=Path("data/stock_scale"))
            s.add_argument("--preset",choices=("smoke","stock"),default="smoke")
            s.add_argument("--require-historical-init",action="store_true")
            s.add_argument("--feature-cache",type=Path,help="Reuse stock training features in this local directory")
        else:
            s.add_argument("--backend",choices=("torch","mlx","auto"),default="torch",
                help="Inference backend (torch=FP32 exact; mlx/auto=Metal bf16 on Apple Silicon when mlx-lm is installed)")
            s.add_argument("--seed",type=int,action="append",required=True)
            s.add_argument("--cap",type=int,default=400)
    return p

def main():
    p=cli_parser();a=p.parse_args()
    if a.command=="verify-data":
        lock,rows=data.checked(a.data)
        out={"no_model":True,"d4_and_episode_disjoint":True,"splits":{k:len(v) for k,v in rows.items()}}
    elif a.command=="fetch-assets":
        from .assets import fetch
        out=fetch(a.out)
    elif a.command=="experiment":
        from .experiment import run
        from .training_progress import watch_training
        with watch_training(a.out,a.command):
            out=run(a.config,a.out,a.resume)
        # Detailed metrics remain in the local result artifact, not a huge console dump.
        out={k:out[k] for k in ("status","train_rows","dev_rows","finalists","reason") if k in out}
    elif a.command=="improve":
        from .improve import run
        from .training_progress import watch_training
        with watch_training(a.out,a.command):
            out=run(a.config,a.out,a.resume)
        out={k:out[k] for k in ("status","stage","selected_arm","candidate_games","final_test_seeds_used","reason") if k in out}
    elif a.command=="correction":
        from .correction import run
        from .training_progress import watch_training
        with watch_training(a.out,a.command):
            out=run(a.config,a.out,a.resume)
        out={k:out[k] for k in ("status","stage","candidate_games","final_test_seeds_used","reason") if k in out}
    elif a.command=="round6-b18":
        from .round6_b18 import run
        out=run(a.config,a.out,a.resume)
        out={k:out[k] for k in ("status","stage","candidate_games","reference_games_reused","final_test_seeds_used","reason") if k in out}
    elif a.command=="round6-order":
        from .round6_order import run
        from .training_progress import watch_training
        with watch_training(a.out,a.command):
            out=run(a.config,a.out,a.b18_run,a.resume)
        out={k:out[k] for k in ("status","stage","b18_candidate_games","order_candidate_games","incumbent","final_test_seeds_used","reason") if k in out}
    elif a.command=="round7-scale":
        from .round7_scale import run
        from .training_progress import watch_training
        with watch_training(a.out,a.command):
            out=run(a.config,a.out,a.resume)
        out={k:out[k] for k in ("status","sizes","candidate_games","selection","final_test_seeds_used","reason") if k in out}
    elif a.command=="evaluate-gameplay":
        from .gameplay_baseline import run
        out=run(a.config,a.out,a.resume,a.seconds,baseline_from=a.baseline_from,fresh_baseline=a.fresh_baseline)
        out={k:out[k] for k in ("status","total_completed_games","baseline_reused_games","summary","reason") if k in out}
    elif a.command=="evaluate-staged-gameplay":
        from .staged_gameplay import run
        out=run(a.config,a.out,a.resume,a.seconds)
        out={k:out[k] for k in ("status","stage","candidate_games","reference_games_reused","screening_decision","summary","reason") if k in out}
    else:
        if a.threads<1 or (a.command=="play" and a.cap<1):p.error("threads/cap must be positive")
        if a.command=="train" and a.feature_cache is not None and a.preset!="stock":p.error("--feature-cache requires --preset stock")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
        from . import native
        if a.command=="train":
            from .training_progress import watch_training
            with watch_training(a.out,a.command):
                out=native.train(a,*data.checked(a.data))
        else:out=native.play(a)
    print(json.dumps(out,allow_nan=False,indent=2))

if __name__=="__main__":main()
