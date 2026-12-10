# apex-agents-rl: start-up notes for Claude sessions

Before answering anything about this project, catch up in this order:

1. `README.md` → **Results at a glance** and **Next**, then the newest `stageN/RESULTS.md`: where the project stands.
2. `sessions/INDEX.md`: every earlier session, newest first.
3. The newest digest in `sessions/`: read its **last ~300 lines** (the latest asks, replies and the last compaction summary). Read further back only when a question needs it.
4. `DECISIONS.md`: locked choices. Don't re-open a locked row unless the user asks.

For exact details (a command, an error message, a number), `grep` the raw transcripts in `sessions/raw/*.jsonl`. **Never read a raw file whole**: each is many MB.

## Git

Public repo: `github.com/aaryan0bb/apex-agents-rl`. This repo has its own identity (`git config --local`: Aaryan Goyal, the aaryan0bb noreply email, signing off); never touch the global git config, which is a work identity.
- Commit after each verified step: one small commit per change that ran and was checked, subject like `stage 4: ...` / `docs: ...` / `fix: ...`, numbers in the body.
- No `Co-Authored-By` line.
- Push at the end of each session. Never commit `.env`, `sessions/`, `data/`, `external/` or `stage*/results/` (all git-ignored).

## Session transcripts

How it's saved: a Stop/SessionEnd hook in `~/.claude/settings.json` runs `scripts/save_session.py` after every turn. A session is saved when its working directory is inside this repo (or it was saved before), so launch Claude Code from this folder. `sessions/` is git-ignored because it holds pasted keys and APEX task content. Digests redact keys from `.env`; raw copies do not.
