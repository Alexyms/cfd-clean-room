"""The device object code of the class step's kernels, 34da87d against the checkout (prompt 101b).

    python3 docs/reports/probe101/sass101.py OUT.json        # under WSL2

The first round's timings (T4 to T7, T10) were made with the code of 34da87d's parent,
7c98106; round 1 changed the host side of a step, added a third form of the Jacobi
iteration and cleared an error a failed call left. This builds the device library at
34da87d and at the checkout (CUDA on, under -Werror, the same flags), takes
``cuobjdump -sass`` of ``transport.cu.o`` in each, and compares the kernels one by one: the
timings stand for the code that did not change. The fused kernel is a template since round 1
(its second instantiation is the unrolled form's), so the old kernel is compared with the
instantiation of the same name and the new one is counted.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NVCC = "/usr/local/cuda-13.3/bin/nvcc"
CUOBJDUMP = "/usr/local/cuda-13.3/bin/cuobjdump"
CUFILT = "/usr/local/cuda-13.3/bin/cu++filt"
OLD_COMMIT = "34da87d"


def sh(command: list[str], **kwargs: object) -> str:
    """A command's output, an error on a failure."""
    done = subprocess.run(command, capture_output=True, text=True, check=True, **kwargs)
    return done.stdout


def build(source: Path, build_dir: Path) -> Path:
    """The device library built under -Werror; the path of transport.cu.o."""
    sh(
        [
            "cmake", "-S", str(source / "core"), "-B", str(build_dir), "-G", "Ninja",
            "-DCFD_CORE_CUDA=ON", "-DCFD_CORE_PYTHON=OFF", "-DCFD_CORE_WERROR=ON",
            f"-DCMAKE_CUDA_COMPILER={NVCC}",
        ]
    )  # fmt: skip
    sh(["cmake", "--build", str(build_dir), "--target", "cfdcore_cuda"])
    return (
        build_dir
        / "CMakeFiles"
        / "cfdcore_cuda.dir"
        / "cuda"
        / "src"
        / "transport.cu.o"
    )


def kernels(obj: Path) -> dict[str, str]:
    """Each kernel's SASS by its name (a template's flag kept)."""
    text = sh([CUOBJDUMP, "-sass", str(obj)])
    out: dict[str, str] = {}
    pattern = r"\n\s*Function : (\S+)\n(.*?)(?=\n\s*Function : |\Z)"
    for m in re.finditer(pattern, text, re.S):
        raw = sh([CUFILT, m.group(1)]).strip()
        flag = re.search(r"fused_kernel<(?:true|false|\(bool\)[01])>", raw)
        name = (
            re.sub(r"^(void )?(\w+::)*(<unnamed>::)?", "", raw)
            .split("(")[0]
            .split("<")[0]
        )
        if flag:
            name = flag.group(0).replace("(bool)", "")
        out[name] = m.group(2)
    return out


def main() -> int:
    """Build both, compare, write the record."""
    home = Path.home() / "builder101b" / "sass"
    sh(["rm", "-rf", str(home)])
    (home / "old").mkdir(parents=True)
    archive = subprocess.run(
        ["git", "archive", OLD_COMMIT, "core"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout
    subprocess.run(["tar", "-x", "-C", str(home / "old")], input=archive, check=True)
    old = kernels(build(home / "old", home / "old_build"))
    new = kernels(build(ROOT, home / "new_build"))
    rows = []
    for name in sorted(set(old) | set(new)):
        if name.startswith("fused_kernel"):
            continue
        if name not in old or name not in new:
            rows.append([name, "only in " + ("new" if name not in old else "old")])
        else:
            rows.append([name, "same" if old[name] == new[name] else "different"])
    record = {
        "old": OLD_COMMIT,
        "kernels": rows,
        "fused_old_lines": len(old["fused_kernel"].splitlines()),
        "fused_false_equals_old": new["fused_kernel<0>"] == old["fused_kernel"],
        "fused_true_lines": len(new["fused_kernel<1>"].splitlines()),
    }
    Path(sys.argv[1]).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(record["kernels"]), record["fused_false_equals_old"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
