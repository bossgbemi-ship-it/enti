"""Command line: enti serve, enti listen, enti call, and so on."""

import argparse
import json
import os
import secrets
import sys

from .audio import EarError


def main(argv=None):
    p = argparse.ArgumentParser(prog="enti", description="An ear any AI can plug into.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("mcp", help="run as a local connector over stdio")
    s = sub.add_parser("serve", help="run as a web connector, web API and page")
    s.add_argument("--host", default=os.environ.get("ENTI_HOST", "127.0.0.1"))
    s.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    sub.add_parser("key", help="make a secret key")
    sub.add_parser("models", help="download the big models now instead of on first use (about 170 MB)")
    a = sub.add_parser("add", help="add a song from a file or link")
    a.add_argument("source")
    a.add_argument("--title")
    a.add_argument("--blind", action="store_true", help="hide the title from the AI")
    n = sub.add_parser("listen", help="add a file and print its score")
    n.add_argument("source")
    c = sub.add_parser("call", help="call any tool, for example: enti call focus '{\"song\":\"ID\",\"on\":\"rhythm\"}'")
    c.add_argument("tool")
    c.add_argument("args", nargs="?", default="{}")
    c.add_argument("-o", "--out", help="where to write a picture or clip")
    e = sub.add_parser("export", help="turn songs and feel notes into training data for the implant")
    e.add_argument("folder")
    t = sub.add_parser("train", help="train an implant")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--llm", required=True, help="an open model, for example Qwen/Qwen3-4B")
    t.add_argument("--encoder", default="laion/larger_clap_music")
    t.add_argument("--steps", type=int, default=2000)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--lr", type=float, default=3e-4)
    args = p.parse_args(argv)
    try:
        run(args)
    except EarError as err:
        sys.exit(f"enti: {err}")


def run(args):
    from . import ear, server
    if args.cmd == "mcp":
        server.build().run("stdio")
    elif args.cmd == "serve":
        server.serve(args.host, args.port, os.environ.get("ENTI_KEY"))
    elif args.cmd == "models":
        from . import models
        for name in models.BIG:
            print(name, models.fetch(name))
    elif args.cmd == "key":
        print(secrets.token_urlsafe(24))
    elif args.cmd == "add":
        print(ear.add_song(args.source, args.title, args.blind))
    elif args.cmd == "listen":
        from .library import add_file
        print(ear.listen(add_file(args.source).id))
    elif args.cmd == "call":
        if args.tool not in server.TOOLS:
            raise EarError(f"Tools: {', '.join(server.TOOLS)}")
        try:
            out = server.call(args.tool, json.loads(args.args))
        except (TypeError, ValueError) as e:
            raise EarError(f"Check the arguments: {e}")
        if isinstance(out, bytes):
            if not args.out:
                raise EarError("That returns a file. Add -o picture.png or -o clip.mp3")
            with open(args.out, "wb") as f:
                f.write(out)
        else:
            print(out)
    elif args.cmd == "export":
        from .implant.data import export
        print(export(args.folder))
    elif args.cmd == "train":
        from .implant.train import train
        train(args.data, args.out, args.llm, args.encoder, args.steps, args.batch, args.lr)


if __name__ == "__main__":
    main()
