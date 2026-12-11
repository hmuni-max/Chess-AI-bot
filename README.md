# Chess960 ChessBot League engine · clock-reserve build

The referee calls `get_move(board, time_limit)` in Python 3.11. The bot uses the standard library and the league's chess package. It starts each game with empty search and learning tables.

At the root, the bot screens a legal fallback for an immediate mating reply. It uses iterative-deepening alpha-beta search with a 145 ms search deadline at the 250 ms setting (75% of the budget at 500 ms and 1 s). A completed iteration determines the incumbent. If a short search proves a forcing sequence of checks ending in mate against that move, the bot removes it, tests alternatives against the same threat and restarts the search. Before returning, it checks the selected move for mate in one and tries legal alternatives until 160 ms at the 250 ms setting (85% at 500 ms and 1 s) if it finds a mating reply. When the proof budget expires or the defence branches too widely, the threat can go undetected.

Later quiet moves at depth two and above can receive a reduced search; a move that beats alpha is searched again at full depth. The root also searches check evasions at ordinary depth. Interior nodes exclude captures, promotions, castling, checks and evasions.

Move ordering uses cached moves, previous root scores, captures and a per-game table of quiet-move cutoff results. The bot skips learner updates at infinite beta. Captures and promotions extend ordinary search by up to four additional plies. Checked positions always search legal evasions subject to the deadline and hard recursion limit. The first iteration limits ordinary capture continuation to one additional ply. Later iterations use four. At either capture horizon it may follow one immediate recapture on the same square.

The Chess960 evaluation blends central pawn control and available bishop diagonals with material and placement with pawn structure, king cover, exposure along files and diagonals and available knight moves. Variant boards use the general outcome and legality path.

The referee supplies the position and history on each call. The bot restores the board when leaving a branch. Only the bot and this README belong in the competition ZIP.

## Run locally

Use Python 3.11 and the dependencies from the official league starter kit. From the starter kit directory, run the commands below with the repository path adjusted to your checkout.

```bash
python validate.py ../Chess-AI-bot
python validate.py --round 2 ../Chess-AI-bot
python make_submission.py ../Chess-AI-bot
```

## Timing and move quality

The clock-reserve build played both colours on 25 Chess960 starts against its local replay-defence predecessor at 250 ms per move. It won 19, drew 8 and lost 23. Referee timings include the worker round trip.

| Timing | Clock-reserve build | Replay-defence predecessor |
|---|---:|---:|
| Mean | 140.8 ms | 175.4 ms |
| 99th percentile | 153.1 ms | 196.0 ms |
| Maximum | 166.6 ms | 240.7 ms |
| Moves over 250 ms | 0 / 2,989 | 0 / 2,992 |

The build passed the league validator, including its eight variant checks. It also found all 45 replay mates in one and avoided immediate mate in all four defensive regression positions. The larger timing reserve traded some playing strength for lower latency in this match.

[Official starter kit and competition rules](https://github.com/amritas191106/chessbot-league-starter-kit/tree/ec76d42f8cdc83a046f46d238c18ba48bd2c739e)
