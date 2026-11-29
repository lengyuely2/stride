"""Fix to the EdgeTAM repo needed for training (safe to run more than once):
sam2/modeling/perceiver.py, forward_2d: .view() on an expanded tensor crashes whenever more than
one object is in a batch (training always has 2: target + look-alike) -> .reshape()."""
import re, sys
repo = sys.argv[1] if len(sys.argv) > 1 else "EdgeTAM"

p = f"{repo}/sam2/modeling/perceiver.py"
s = open(p).read()
a = s.index("    def forward_2d(self, x):")
b = s.find("\n    def ", a + 10)
b = len(s) if b < 0 else b
body = s[a:b].replace(".view(", ".reshape(")
if body != s[a:b]:
    open(p, "w").write(s[:a] + body + s[b:])
    print("patched", p)
else:
    print("already patched", p)

