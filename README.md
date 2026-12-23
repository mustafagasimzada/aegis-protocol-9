# Protocol 9: a day-gate test on the CIC IoT Dataset 2022

This repository fixes, in public, how the data will be evaluated **before the data have been downloaded**. It belongs to the article in preparation "Enforce on Evidence: Budgeting False
Quarantine and Outage at IoT Gateways".

**Status: fixed on December 23, 2026, 17:56 UTC. Not run yet.** The result will be added here whatever it is.

## What is tested
A gateway that quarantines IoT devices on its own learns 9 days of a healthy device and is designed to act falsely on at most one later day in ten. In two laboratories one odd learning day made it miss
attacks. A variant with 19 learning days and a level that tolerates one odd day keeps the same bound and found more, but it was chosen after its results had been seen. This test asks whether that
holds on devices that played no part in the choice. Both endpoints and the conditions for success are in [PROTOCOL-9.md](PROTOCOL-9.md).

## Files
| File | Content |
|---|---|
| `PROTOCOL-9.md` | question, data, gates, attacks, endpoints, rules |
| `PROTOCOL-9.sha256` | SHA-256 of the protocol, the scripts and everything they import |
| `check_hashes.py` | compares the files with these hashes |
| `code/longrun/cic_sessions.py` | turns the captures into counts per second; stores no contents and no remote addresses |
| `code/longrun/cic_eval.py` | the evaluation; it is run once |
| `code/longrun/test_cic.py` | self-test of both on generated captures |
| other files in `code/longrun/` | what these scripts import |
| `data/attack_packets.npz` | times and lengths of the packets of 54 botnet sequences, derived from N-BaIoT |

SHA-256 of `PROTOCOL-9.sha256` itself: `34c2a6bdc3d2f310c981a7f2ec3c13feb290af5cccf8a8753fe4119dd3cbbf54`

## Check and run
    python check_hashes.py                                  # 20 of 20 files unchanged
    pip install numpy scipy numba pandas
    python code/longrun/test_cic.py EMPTY_FOLDER            # ends with ALL GOOD
    python code/longrun/cic_sessions.py FOLDER_WITH_IDLE_AND_ACTIVE

## Data sources
- CIC IoT Dataset 2022, Canadian Institute for Cybersecurity, University of New Brunswick: S. Dadkhah et al., "Towards the development of a realistic multidimensional IoT profiling dataset", PST 2022,
  doi 10.1109/PST55820.2022.9851966. Not included here.
- N-BaIoT: Y. Meidan et al., "N-BaIoT: Network-based detection of IoT botnet attacks using deep autoencoders", IEEE Pervasive Computing, 2018; UCI Machine Learning Repository,
  doi 10.24432/C5RC8J, CC BY 4.0. `data/attack_packets.npz` is derived from it: packet times and lengths were recovered from the published features.

Mustafa Gasimzada, Department of Computer Engineering, Middle East Technical University, Ankara
