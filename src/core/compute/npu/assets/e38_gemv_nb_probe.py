"""Stage 62 probe: generates e38_nb{1,2,8,16}.py (e34 with NB blocks per dispatch; NB 8/16 fail on the 16-BD shim limit)."""
import re,sys
d=__import__("os").path.expanduser("~/git/gufo/src/core/compute/npu/assets/")
src=open(d+"e34_gemv4_q8.py").read()
for nb in (1,2,8,16):
    s=src
    A=", ".join(f"A{i}: In" for i in range(nb)); B=", ".join(f"B{i}: In" for i in range(nb)); C=", ".join(f"C{i}: Out" for i in range(nb))
    old="def gemv4_q8_kernel(A0: In, A1: In, A2: In, A3: In, B0: In, B1: In, B2: In, B3: In, C0: Out, C1: Out, C2: Out, C3: Out):"
    assert old in s
    s=s.replace(old,f"def gemv4_q8_kernel({A}, {B}, {C}):")
    old2="def seq(a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, *hdls):"
    assert old2 in s
    la=", ".join(f"a{i}" for i in range(nb)); lb=", ".join(f"b{i}" for i in range(nb)); lc=", ".join(f"c{i}" for i in range(nb))
    s=s.replace(old2,f"def seq({la}, {lb}, {lc}, *hdls):")
    old3="As, Bs, Cs = (a0, a1, a2, a3), (b0, b1, b2, b3), (c0, c1, c2, c3)"
    assert old3 in s
    s=s.replace(old3,f"As, Bs, Cs = ({la},), ({lb},), ({lc},)")
    assert "NB = 4" in s
    s=s.replace("NB = 4",f"NB = {nb}")
    s=s.replace("gemv x4:",f"gemv x{nb}:")
    open(d+f"e38_nb{nb}.py","w").write(s)
print("ok")