# ChessBot League bot v3

A single-file Python 3.11 bot for the ChessBot League 2026 Chess960 competition. The league calls `get_move(board, time_limit)` with a python-chess board and a time budget in seconds. The bot uses the `chess` module from the starter kit.

## Strategies from the first build

V3 still uses **iterative deepening** to run negamax with alpha-beta pruning at increasing depths. It tries previously preferred moves, captures, and promotions early, and uses a **transposition table** to reuse earlier search results. **Quiescence search** follows captures, promotions, and replies to checks at the end of a search line so the bot can account for immediate tactics.

The first build also scored material and piece placement by blending middlegame and endgame values. Later builds added bishop-pair and pawn-structure scoring and **killer-move ordering**, which prioritizes quiet moves that previously let the search prune a branch at the same distance from the current position. V3 keeps a legal fallback ready and reserves 22% of each move budget for timing overhead.

## Changes since v1

- **Selective check extension.** When the opponent’s immediate reply gives check and there is only one legal evasion, the bot searches that line two half-moves deeper.
- **Principal variation search.** The bot searches the first candidate move with a full scoring window. It tests later moves with a narrow window and re-searches a move if it could improve on the current best.

## Run locally

Copy the v3 source into the official starter kit as `my_bot/bot.py` and copy this README into the same folder. Run the following from the starter kit folder with your Python environment active.

```bash
python play_local.py --me my_bot --vs level2 --games 10 --time 0.25
python validate.py my_bot
python validate.py --round 2 my_bot
```

To compare versions, pass the path to the other bot with `--vs`. Use an even game count so both bots play both colours from each start, and save the seed and PGN for repeat tests.

## Local benchmarks

These are local matches against v2, played from fresh Chess960 starts with both colours.

| Time per move | Games | v3 results | v3–v2 score |
|---|---:|---|---:|
| 0.25 s | 16 | 8 wins, 3 draws, 5 losses | 9.5–6.5 |
| 0.50 s | 8 | 2 wins, 3 draws, 3 losses | 3.5–4.5 |

V3 passed the official validator at both time limits and avoided the forced mate in the Game 7 replay. V3 led at the qualifier clock. The shorter Round 2 sample slightly favoured v2.

## Build the submission

Run `python make_submission.py` from the starter kit folder. It builds and validates `submission.zip` with `bot.py` and `README.md`. The league expects the Python file to be named `bot.py` inside the ZIP.

[Official starter kit and competition rules](https://github.com/amritas191106/chessbot-league-starter-kit/tree/ec76d42f8cdc83a046f46d238c18ba48bd2c739e)
