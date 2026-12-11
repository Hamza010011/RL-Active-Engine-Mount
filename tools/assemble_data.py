"""Rebuild the one stored file that was too large to ship whole, after unpacking the data archives.

The code package (Boutera_RL_project_code.zip) leaves out the stored trained policies and evaluation arrays of
Stages 1-5. They come in the data archives Boutera_RL_project_data_01.zip ... _07.zip (each below 25 MiB, each a
complete ZIP). Unpack the code package and every data archive into the same folder (each has the top folder
rl-active-mount/), then, from rl-active-mount/:

  python tools/assemble_data.py

It rebuilds results_ext6/eval/eval_interp.npz (47,721,049 bytes, above the 25 MiB archive limit) byte for byte from its
two parts in data_parts/eval_interp/ (each part is itself a valid .npz holding a subset of the arrays; parts.json
gives their layout), and checks the result against the SHA-256 recorded by the Stage 5 evaluation
(results_ext6/eval/eval_interp.json). It writes only that one file and refuses to overwrite a different file there.
Exit status 0 if the file is in place with the recorded SHA-256. The parts are not needed afterwards."""
import hashlib, json, os, struct, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def zip_members(b):
    """Central directory of a ZIP without ZIP64 end records: [(name, local offset, entry bytes)], CD offset."""
    i = b.rfind(b"PK\x05\x06")
    _, _, _, _, n, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", b[i:i + 22])
    out, p = [], cd_off
    for _ in range(n):
        assert b[p:p + 4] == b"PK\x01\x02", "malformed central directory"
        ln, le, lc = struct.unpack("<HHH", b[p + 28:p + 34])
        q = p + 46 + ln + le + lc
        out.append((b[p + 46:p + 46 + ln].decode("utf-8"), struct.unpack("<I", b[p + 42:p + 46])[0], b[p:q]))
        p = q
    assert p == cd_off + cd_size == i, "unexpected ZIP layout"
    return out, cd_off


def rebuild(spec):
    """Original file bytes from its parts: member records in the original order, then the original central directory
    (each part's entry with the original offset restored) and end record."""
    records, entries = {}, {}
    for part in spec["parts"]:
        b = open(os.path.join(ROOT, *part["path"].split("/")), "rb").read()
        mem, cd_off = zip_members(b)
        offs = [o for _, o, _ in mem] + [cd_off]
        for k, (name, off, entry) in enumerate(mem):
            records[name], entries[name] = b[off:offs[k + 1]], entry
    out, pos = [], 0
    for m in spec["members"]:
        assert pos == m["offset"], f"record of {m['name']} out of place"
        out.append(records[m["name"]])
        pos += len(records[m["name"]])
    for m in spec["members"]:
        e = entries[m["name"]]
        out.append(e[:42] + struct.pack("<I", m["offset"]) + e[46:])
    out.append(bytes.fromhex(spec["end_record_hex"]))
    return b"".join(out)


def main():
    spec_file = os.path.join(ROOT, "data_parts", "eval_interp", "parts.json")
    target = os.path.join(ROOT, "results_ext6", "eval", "eval_interp.npz")
    recorded = json.load(open(os.path.join(ROOT, "results_ext6", "eval", "eval_interp.json")))["npz_sha256"]
    ok = True
    if os.path.exists(target) and sha(target) == recorded:
        print("results_ext6/eval/eval_interp.npz: already present with the recorded SHA-256")
    elif os.path.exists(target):
        print("results_ext6/eval/eval_interp.npz exists and differs from the Stage 5 record: not overwritten")
        ok = False
    elif not os.path.exists(spec_file):
        print("data_parts/eval_interp/ is missing: unpack the data archives into this folder first")
        ok = False
    else:
        spec = json.load(open(spec_file))
        assert spec["sha256"] == recorded, "the part layout disagrees with the Stage 5 record"
        paths = [os.path.join(ROOT, *p["path"].split("/")) for p in spec["parts"]]
        missing = [p["path"] for p, f in zip(spec["parts"], paths) if not os.path.exists(f)]
        bad = [p["path"] for p, f in zip(spec["parts"], paths) if os.path.exists(f) and sha(f) != p["sha256"]]
        if missing or bad:
            print(f"parts missing {missing} or damaged {bad}: unpack the data archives again")
            ok = False
        else:
            b = rebuild(spec)
            if len(b) == spec["bytes"] and hashlib.sha256(b).hexdigest() == recorded:
                with open(target, "wb") as f:
                    f.write(b)
                print(f"results_ext6/eval/eval_interp.npz: rebuilt from {len(paths)} parts, {len(b):,} bytes, SHA-256 as recorded")
            else:
                print("results_ext6/eval/eval_interp.npz: rebuild FAILED (size or SHA-256 differs); nothing written")
                ok = False
    print("ASSEMBLY:", "COMPLETE" if ok else "INCOMPLETE")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
