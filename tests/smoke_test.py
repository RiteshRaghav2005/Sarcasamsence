"""Quick self-check:  python tests/smoke_test.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import store
from engine.pipeline import SarcasmEngine

store.init()
e = SarcasmEngine(); e.load_or_train()
cases = [("Oh great, another Monday morning meeting.", 1),
         ("I love this new phone, the camera is amazing.", 0),
         ("Yeah right, like that will ever work \U0001F644", 1),
         ("The train leaves at 7:45 from platform three.", 0)]
ok = 0
for text, want in cases:
    got = e.analyze(text, explain=False)["label"]
    ok += got == want
    print("PASS" if got == want else "FAIL", "|", text)
print(f"\n{ok}/{len(cases)} passed")
sys.exit(0 if ok == len(cases) else 1)
