# Ninth protocol: the level that tolerates one odd day, in a third laboratory

Fixed on December 23, 2026, before any file of the CIC IoT Dataset 2022 had been downloaded, opened or listed by us. The hashes of this file, of the scripts
and of their inputs are in `PROTOCOL-9.sha256`. The scripts had been run on generated captures only (`test_cic.py`), and the evaluation once on days of the
collection of protocol 7 to see that it runs.

## Why
In the first two laboratories one odd commissioning day set the level of the published gate too high on some devices. With 19 instead of 9 commissioning days and the second
largest instead of the largest value, Corollary 4 gives the same bound of 0.1, and more attacks were found. We chose this level after seeing those results. It needs
devices that played no part in the choice.

## Data
CIC IoT Dataset 2022, Canadian Institute for Cybersecurity, University of New Brunswick: Dadkhah et al., "Towards the development of a realistic multidimensional IoT profiling
dataset", PST 2022.
- What we knew before fixing this protocol: the description on the website of the institute; the article of Kostas, Just and Lones (arXiv 2307.08679), who used the same captures; and the table in
  their public repository with the number of packets per device and session. From these: 30 idle sessions (late evening to early morning, nobody in the laboratory) between
  November 2 and December 23, 2021, and 24 active sessions between November 2, 2021 and January 3, 2022, one capture per session; 40 devices with an IP address. We have not seen a packet, a time stamp, a feature or
  a score.
- Used: all idle and all active sessions. Not used: the folders with attacks, power-ups, interactions and scenarios. The dataset gives the hardware addresses of its devices; they are copied
  into `cic_devices.csv` before the evaluation is started. If the dataset holds no such list, every sender of the captures except the gateway enters, and the article says so.
- The laboratory recorded on two network cards. A frame that equals an earlier one in length and in its first 96 bytes, at most 10 ms later, counts once.

## Unit
One session, called a night below. It lasts some hours, not 24. Theorem 2 and Corollary 4 of the article hold for any unit that is exchangeable; a bound of 0.1 per night is
what is tested, not 0.1 per 24 hours. Sessions shorter than one hour are left out. Sessions are taken in the order of their dates.

## Entry
A device enters if it sends in each of the first 19 nights and in at least one later night. Its inbound direction enters if it has traffic in each of the first 19 as well. A later night
without traffic of a stream is not counted for it.

## Gates
All as published: cells of 0.5, novelty, 5 of 5 windows, verified mode (level fixed after commissioning, a night with a false action joins the memory). Nothing is tuned.
- **New gate:** 19 commissioning nights, level = second largest leave-one-night-out value. Bound 2/20.
- **Published gate:** 9 commissioning nights, level = largest value. Bound 1/10.
Both are judged on the nights from the twentieth on, eleven if all sessions can be used.

## Attacks
The 54 botnet sequences of N-BaIoT, two draws each per outbound stream: a judged night and a start, both at random, the same for all gates. At the full rate and with each packet kept
with probability 10 % and 1 %, superposed as in the article (`attacks.py`). An attack counts as found if the gate acts before the sequence ends (at most 300 s).

## Endpoints
1. **Errors:** share of judged stream-nights on which the new gate acts. Success: the upper end of its 95 % interval is below 0.1. With very few false nights the resampled
   interval is too short, so the upper end of the exact binomial interval must be below 0.1 as well.
2. **Detection:** share of attacks found at 10 % of the rate, new gate minus published gate. Success: the lower end of its 95 % interval is above zero.

We call the new level confirmed only if both succeed.

Intervals: 10,000 resamples of groups of devices, 2.5 and 97.5 % quantiles. Devices whose hardware addresses share the first three bytes form one group, because the
laboratory has several copies of some plugs, and copies are not independent.

Secondary, without a success threshold:
- both endpoints for the published gate; full rate and 1 %; delay; 19 nights with the largest value; 9 nights with the second largest; the new gate frozen and with 10 of 30 windows;
- **staged action:** nights and attacks on which the new gate acts again at least 60 s after its first action while the block is in force, so that a quarantine would follow the cap;
- **home budget:** all devices on the same night as one home. Nine nights for the memories, ten for the margin of the worst stream, then eleven judged nights. The number of nights with a
  quarantine on any device, against the bound of 1/11 per night (Corollary 5);
- **infected night:** one random commissioning night holds an attack. Share of attacks of another kind found with the largest and with the second largest value;
- the 100-fold average over nights in random order, for which the bound of 2/20 holds without an assumption on the order;
- **active sessions**, a harder case, since people use the devices: the published gate, commissioned on the first nine and judged on the others; and the new gate, commissioned on the idle nights and
  frozen, on all active sessions.

## Rules
The evaluation runs once: `python cic_eval.py FOLDER OUT`. Everything is reported whatever the outcome, and the recommendation of the article follows it: the new level becomes the default only if both
endpoints are met. If a file cannot be read, the reader may be corrected; the change is listed, and the sessions already read are read again with the corrected reader. If fewer than 22 idle sessions can be
used, the result is reported as inconclusive.

This is a third laboratory with other devices, but again a laboratory, and at night. It says nothing about homes.
