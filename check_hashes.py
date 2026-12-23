#!/usr/bin/env python3
"""Compares every file with the hash in PROTOCOL-9.sha256.   python check_hashes.py"""
import hashlib, os
os.chdir(os.path.dirname(os.path.abspath(__file__))); good = n = 0
for line in open("PROTOCOL-9.sha256").read().splitlines()[1:]:
    h, f = line.split(maxsplit=1); same = hashlib.sha256(open(f, "rb").read()).hexdigest() == h; good += same; n += 1; print("OK       " if same else "DIFFERENT", f)
print(f"{good} of {n} files unchanged")
