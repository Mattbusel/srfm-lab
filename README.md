# SRFM Lab: Markets, measured like spacetime.

English | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | [한국어](README.ko.md)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Physics has a language for sudden change. *Markets need one.*** SRFM Lab treats a price series the way physics treats a worldline. Every bar gets a speed and an interval, and is labeled an ordinary move or a jump; runs of ordinary moves that collapse get flagged as black holes. Around it sits a full lab: backtests, Monte Carlo, paper trading and a loop that hunts for new ideas. Research code, not financial advice.

| **1.7M** | **9** | **21★ · 9 forks** | **0** |
|---|---|---|---|
| [lines of research code](https://github.com/Mattbusel/srfm-lab) | [languages in one lab](https://github.com/Mattbusel/srfm-lab) | [on GitHub](https://github.com/Mattbusel/srfm-lab/stargazers) | [API keys to run the quickstart](https://github.com/Mattbusel/srfm-lab) |

```sh
git clone -c core.longpaths=true https://github.com/Mattbusel/srfm-lab
```

Python 3.12+ · no API keys · [Tools](tools.html)

**Already done.**

- **A lab, not a notebook.** 1.7 million lines across 9 languages: labelers, backtester, Monte Carlo, paper trading.
- **Every bar labeled.** Ordinary move or jump, from special-relativity math on price, volume and momentum.
- **It hunts for its own ideas.** An idea loop proposes, tests and ranks new hypotheses on the data.
- **Runs with no keys.** Clone, run the quickstart on ES futures, see results.

**Where this goes.**

- **A research lab that runs itself.** Built so hypotheses are proposed, tested and discarded faster than a human desk could.
- **A physics vocabulary for regime change.** Where this goes: jumps and collapses as first-class objects in risk models.

Project site: https://mattbusel.github.io/srfm-lab/

## Install

```bash
git clone -c core.longpaths=true https://gitlab.com/mattbusel/srfm-lab
```

## Use

Needs Python 3.12+. No API keys.

```bash
cd srfm-lab
python quickstart.py --symbols ES --horizon 10
```

[Project site](https://srfm-lab.vercel.app/) · [Reference](docs/REFERENCE.md)

More: [docs/DETAILS.md](docs/DETAILS.md)

License: MIT