"""usage:
fish config   [file.toml] [a.b=value ...]                 print the resolved config and its hash
fish tokenize --tokenizer DIR --corpus DIR --heldout DIR --out DIR
fish train    file.toml [a.b=value ...] [--out runs/NAME]  train (resumes if the run folder has a checkpoint)
fish bpb      --heldout DIR --out results.json (--hf MODEL_ID | --ckpt model.pt --config file.toml --tokenizer DIR) [--max-len N]
fish finetune --config file.toml --init model.pt --tokenizer DIR --data pairs.jsonl[.gz] --out DIR [--epochs 3 --lr 1e-4 --absent-frac 0.15]
fish sft      --model fr3on/Fish-135M --data pairs.jsonl[.gz] --out DIR [--epochs 3 --lr 3e-5 --template "{prompt}\\n"]   fine-tune any Hugging Face causal LM
fish instruct-eval --models MODEL [MODEL ...] [--out results.json]   42 fixed Arabic and English prompts, rule-checked (facts, formats, language, loops)
fish ifsuite  --models MODEL [MODEL ...] [--suite main|ctx --out results.json]   530 (main) or 376 (ctx) rule-checked Arabic and English prompts, paired intervals
fish ifeval   --models MODEL [MODEL ...] --scorer-dir DIR --prompts FILE [--by-instruction --out results.json]   IFEval with the official checker
fish qa       --eval items.jsonl --models MODEL [MODEL ...] [--limit N --shots N --train pairs.jsonl --out results.json]   exact match and F1 with intervals
fish data     news|tydi-cite|tydi-sft|squad-ar|cite-sft|instruct ARGS ...     build test and training sets (news_test_set, TyDi citation data, TyDi QA fine-tune data); `fish data NAME -h` for each
fish dump-answers MODEL.pt CONFIG TOKENIZER_DIR ITEMS.json OUT.json [N_PER_LANG]   model replies with question, gold answer and passage, for manual review
fish cite     --model model.pt --config file.toml --tokenizer DIR --items items.json [--hard hard_sets.json] --out results.json
fish diagnose --model model.pt --config file.toml --tokenizer DIR --items items.json --out results.json [--per-lang 100]
fish overlap  --heldout DIR --bins DIR --tokenizer DIR --out overlap.json [--window 13 --workers 8 --clean-out DIR]
fish bootstrap --results a.json [b.json ...] --group NAME [--mode norm|raw --out table.md]   first file = reference for the paired differences
fish export   --ckpt model.pt --config file.toml --tokenizer DIR --out DIR    Hugging Face folder (safetensors + tokenizer + normaliser)
fish eval     --ckpt model.pt --config file.toml --tokenizer DIR | --hf MODEL_ID   [--tasks a,b] [--limit N] --out results.json"""

import argparse, json
from . import config as C


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="fish")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("config")
    c.add_argument("file", nargs="?")
    c.add_argument("overrides", nargs="*")
    k = sub.add_parser("tokenize")
    for f in ("tokenizer", "corpus", "heldout", "out"):
        k.add_argument(f"--{f}", required=True)
    t = sub.add_parser("train")
    t.add_argument("file")
    t.add_argument("overrides", nargs="*")
    t.add_argument("--out")
    e = sub.add_parser("eval")
    e.add_argument("--ckpt")
    e.add_argument("--config")
    e.add_argument("--tokenizer")
    e.add_argument("--hf")
    e.add_argument("--tasks", default="hellaswag,arc_easy,arabicmmlu,alghafa_exams")
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--out", required=True)
    b = sub.add_parser("bpb")
    b.add_argument("--heldout", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--hf")
    b.add_argument("--ckpt")
    b.add_argument("--config")
    b.add_argument("--tokenizer")
    b.add_argument("--max-len", type=int, default=1024)
    o = sub.add_parser("overlap")
    [o.add_argument(f"--{x}", required=True) for x in ("heldout", "bins", "tokenizer", "out")]
    o.add_argument("--window", type=int, default=13)
    o.add_argument("--workers", type=int, default=8)
    o.add_argument("--clean-out", default="")
    bs = sub.add_parser("bootstrap")
    bs.add_argument("--results", nargs="+", required=True)
    bs.add_argument("--group", required=True)
    bs.add_argument("--mode", default="norm", choices=["norm", "raw"])
    bs.add_argument("--draws", type=int, default=10000)
    bs.add_argument("--out", default="")
    x = sub.add_parser("export")
    [x.add_argument(f"--{k}", required=True) for k in ("ckpt", "config", "tokenizer", "out")]
    f = sub.add_parser("finetune")
    [f.add_argument(f"--{x}", required=True) for x in ("config", "data", "out")]
    f.add_argument("--init", default="")
    f.add_argument("--tokenizer", default="")
    f.add_argument("--holdout", type=int, default=0)
    f.add_argument("--limit", type=int, default=0)
    f.add_argument("--hf", default="")
    f.add_argument("--epochs", type=int, default=3)
    f.add_argument("--lr", type=float, default=1e-4)
    f.add_argument("--absent-frac", type=float, default=0.15)
    f.add_argument("--max-len", type=int, default=2048)
    f.add_argument("--fit-with", default="")
    f.add_argument("--seed", type=int, default=0)
    dt = sub.add_parser("data")
    dt.add_argument(
        "which", choices=["news", "tydi-cite", "tydi-sft", "squad-ar", "cite-sft", "instruct"]
    )
    dt.add_argument("args", nargs=argparse.REMAINDER)
    dm = sub.add_parser("dump-answers")
    dm.add_argument("args", nargs=argparse.REMAINDER)
    sf = sub.add_parser("sft")
    sf.add_argument("--data", required=True)
    sf.add_argument("--out", required=True)
    sf.add_argument("--model", default="fr3on/Fish-135M", help="Hugging Face id or a folder")
    sf.add_argument("--template", default="{prompt}\n")
    sf.add_argument("--epochs", type=float, default=3)
    sf.add_argument("--lr", type=float, default=3e-5)
    sf.add_argument("--micro", type=int, default=8)
    sf.add_argument("--accum", type=int, default=4)
    sf.add_argument("--max-len", type=int, default=1024)
    sf.add_argument("--holdout", type=int, default=200)
    sf.add_argument("--eval-every", type=int, default=100)
    sf.add_argument("--warmup", type=float, default=0.05)
    sf.add_argument("--weight-decay", type=float, default=0.0)
    sf.add_argument("--max-examples", type=int, default=0)
    sf.add_argument("--samples", type=int, default=3)
    sf.add_argument("--seed", type=int, default=0)
    ie = sub.add_parser("instruct-eval")
    ie.add_argument("--models", nargs="+", required=True)
    ie.add_argument("--max-new", type=int, default=80)
    ie.add_argument("--out", default="")
    isu = sub.add_parser("ifsuite")
    isu.add_argument("--models", nargs="+", required=True)
    isu.add_argument("--suite", choices=["main", "ctx"], default="main")
    isu.add_argument("--max-new", type=int, default=60)
    isu.add_argument("--bs", type=int, default=32)
    isu.add_argument("--template", default=None)
    isu.add_argument("--rep-pen", type=float, default=1.15)
    isu.add_argument("--seed", type=int, default=0)
    isu.add_argument("--out", default="")
    ife = sub.add_parser("ifeval")
    ife.add_argument("--models", nargs="+", required=True)
    ife.add_argument(
        "--scorer-dir", required=True, help="folder that contains instruction_following_eval/"
    )
    ife.add_argument("--prompts", required=True, help="the official input_data.jsonl")
    ife.add_argument("--max-new", type=int, default=256)
    ife.add_argument("--bs", type=int, default=16)
    ife.add_argument("--rep-pen", type=float, default=1.05)
    ife.add_argument("--limit", type=int, default=0, help="only the first N prompts (smoke test)")
    ife.add_argument("--by-instruction", action="store_true")
    ife.add_argument("--out", default="")
    qa = sub.add_parser("qa")
    qa.add_argument("--eval", required=True)
    qa.add_argument("--models", nargs="+", required=True)
    qa.add_argument("--limit", type=int, default=0)
    qa.add_argument("--max-new", type=int, default=24)
    qa.add_argument("--shots", type=int, default=0)
    qa.add_argument("--train", default="")
    qa.add_argument("--draws", type=int, default=10000)
    qa.add_argument("--out", default="")
    ct = sub.add_parser("cite")
    [ct.add_argument(f"--{x}", required=True) for x in ("config", "items", "out")]
    ct.add_argument("--model", default="")
    ct.add_argument("--tokenizer", default="")
    ct.add_argument("--hf-dir", default="")
    ct.add_argument("--hard")
    ct.add_argument("--holdout", default="")
    ct.add_argument("--max-len", type=int, default=2048)
    ct.add_argument("--per-lang", type=int, default=200)
    ct.add_argument("--clean", action="store_true")
    ct.add_argument("--batch", type=int, default=8)
    ct.add_argument("--max-new", type=int, default=40)
    d = sub.add_parser("diagnose")
    [
        d.add_argument(f"--{x}", required=True)
        for x in ("model", "config", "tokenizer", "items", "out")
    ]
    d.add_argument("--per-lang", type=int, default=100)
    a = p.parse_args(argv)
    if a.cmd == "config":
        cfg = C.load(a.file, a.overrides)
        print(json.dumps(C.to_dict(cfg), indent=1))
        print("hash", C.config_hash(cfg))
    elif a.cmd == "tokenize":
        from .stages.tokenize import tokenize_groups

        tokenize_groups(a.tokenizer, a.corpus, a.heldout, a.out)
    elif a.cmd == "train":
        from .train.trainer import Trainer

        cfg = C.load(a.file, a.overrides)
        Trainer(cfg, a.out or f"runs/{cfg.run}").run()
    elif a.cmd == "finetune":
        from .stages.finetune import finetune

        finetune(
            C.load(a.config),
            a.init,
            a.tokenizer,
            a.data,
            a.out,
            a.epochs,
            a.lr,
            a.absent_frac,
            max_len=a.max_len,
            holdout=a.holdout,
            limit=a.limit,
            hf=a.hf,
            fit_with=a.fit_with,
            seed=a.seed,
        )
    elif a.cmd == "data":
        import importlib

        mod = {
            "news": "news",
            "tydi-cite": "tydi_cite",
            "tydi-sft": "tydi_sft",
            "squad-ar": "squad_ar",
            "cite-sft": "cite_sft",
            "instruct": "instruct",
        }[a.which]
        importlib.import_module(f"fish.data.{mod}").main(a.args)
    elif a.cmd == "dump-answers":
        from .evals import dump_answers

        dump_answers.main(a.args)
    elif a.cmd == "sft":
        from .stages.sft import sft

        sft(
            a.model,
            a.data,
            a.out,
            a.template,
            a.epochs,
            a.lr,
            a.micro,
            a.accum,
            a.max_len,
            a.holdout,
            a.eval_every,
            a.warmup,
            a.weight_decay,
            a.max_examples,
            a.samples,
            a.seed,
        )
    elif a.cmd == "instruct-eval":
        from .evals import instruct

        instruct.run(a.models, a.out, a.max_new)
    elif a.cmd == "ifsuite":
        from .evals import ifsuite

        ifsuite.run(a.models, a.suite, a.out, a.max_new, a.bs, a.template, a.rep_pen, a.seed)
    elif a.cmd == "ifeval":
        from .evals import ifeval

        ifeval.run(
            a.models,
            a.prompts,
            a.scorer_dir,
            a.out,
            a.max_new,
            a.bs,
            a.rep_pen,
            a.limit,
            a.by_instruction,
        )
    elif a.cmd == "qa":
        from .evals import qa

        qa.run(a.models, a.eval, a.limit, a.max_new, a.shots, a.train, a.draws, a.out)
    elif a.cmd == "diagnose":
        import torch
        from .evals import diagnose
        from .plugins import load_builtin
        from .registry import MODELS
        from .tokenization import Tokenizer

        load_builtin()
        cfg = C.load(a.config)
        model = MODELS.get(cfg.model.name)(cfg.model, 2048)
        model.load_state_dict(torch.load(a.model, map_location="cpu"))
        model = model.bfloat16().cuda().eval()
        diagnose.run(
            model, Tokenizer(a.tokenizer), json.load(open(a.items))["items"], a.per_lang, out=a.out
        )
    elif a.cmd == "cite":
        import torch
        from .evals import cite
        from .plugins import load_builtin
        from .registry import MODELS
        from .tokenization import Tokenizer

        load_builtin()
        cfg = C.load(a.config)
        if a.hf_dir:
            from transformers import AutoModelForCausalLM
            from .stages.finetune import HFTokenizer

            model = (
                AutoModelForCausalLM.from_pretrained(a.hf_dir, torch_dtype=torch.bfloat16)
                .cuda()
                .eval()
            )
            tok = HFTokenizer(a.hf_dir)
        else:
            model = MODELS.get(cfg.model.name)(cfg.model, a.max_len)
            model.load_state_dict(torch.load(a.model, map_location="cpu"))
            model = model.bfloat16().cuda().eval()
            tok = Tokenizer(a.tokenizer)
        cite.run(
            model,
            tok,
            json.load(open(a.items))["items"],
            json.load(open(a.hard)) if a.hard else None,
            a.out,
            a.per_lang,
            clean=a.clean,
            batch=a.batch,
            max_new=a.max_new,
        )
        if a.holdout:
            from .evals import pairs

            pairs.run(model, tok, a.holdout, out=a.out.replace(".json", "_holdout.json"))
    elif a.cmd == "bpb":
        from .evals import bpb, scoring

        if a.hf:
            scorer, ours = scoring.load_hf_scorer(a.hf), False
        elif a.ckpt and a.config and a.tokenizer:
            scorer, ours = scoring.load_fish_scorer(a.ckpt, C.load(a.config), a.tokenizer), True
        else:
            p.error("bpb needs --hf MODEL_ID, or --ckpt with --config and --tokenizer")
        bpb.run(scorer, a.heldout, a.out, ours, a.max_len)
    elif a.cmd == "overlap":
        from .evals import overlap

        overlap.run(
            a.heldout, a.bins, a.tokenizer, a.out, a.window, a.workers, clean_dir=a.clean_out
        )
    elif a.cmd == "bootstrap":
        from .evals import bootstrap

        text = bootstrap.table(a.results, a.group, a.mode, a.draws)
        print(text)
        if a.out:
            open(a.out, "w").write(text)
    elif a.cmd == "export":
        from .export import export_hf

        export_hf(a.ckpt, C.load(a.config), a.tokenizer, a.out)
    elif a.cmd == "eval":
        from .evals.run import run_tasks
        from .evals import scoring

        if a.hf:
            scorer = scoring.load_hf_scorer(a.hf)
        elif a.ckpt and a.config and a.tokenizer:
            scorer = scoring.load_fish_scorer(a.ckpt, C.load(a.config), a.tokenizer)
        else:
            p.error("eval needs --hf MODEL_ID, or --ckpt with --config and --tokenizer")
        run_tasks(scorer, a.tasks.split(","), a.limit, a.out)


if __name__ == "__main__":
    main()
