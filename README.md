# ChessBot League 2026

A standalone, neural-network-free Python bot for the Quant Club IIT Bombay Chess960 competition. Given a `chess.Board` and a time budget, the bot returns a legal `chess.Move`.

## Which version to use

| Version | Status | What it does |
| --- | --- | --- |
| **v6** | Recommended competition build | Uses classical search and evaluation with roughly 86% of the move budget reserved for search. |
| **v7** | Experimental build | Adds a specialized evaluation for king and queen versus a lone king. It rewards restricting the defending king’s space and bringing the attacking king closer. |

## How the bot works

- **Iterative deepening** searches one depth at a time. The bot starts with a legal fallback and updates its choice as the search progresses.
- **Alpha-beta search and move ordering** try promising moves early so the bot can spend more time on lines that could change its decision.
- **A transposition table** reuses results when different move orders reach the same position. Cached scores account for relevant game history.
- **Quiescence search** continues through captures, promotions, and forced replies to check so the bot can evaluate positions after immediate tactics settle.
- **Classical evaluation** scores material, piece placement, pawn structure, and king shelter. The score changes as the game moves toward the endgame.

The bot uses `python-chess` for legal moves and game rules. V7 uses a separate search cache for its queen endgame evaluation.

## Test results

At the qualifier clock of **0.25 seconds per move**:

- V6 beat v5 **13.5–10.5** over 24 local games.
- V7 checkmated before the 200-ply cap in **16 of 16** fresh queen-and-king test positions. V6 converted **7 of 16**.
- V7 scored **7–9** against v6 in 16 full Chess960 games, with two v7 timeouts. None of those games reached a position where v7’s queen endgame feature activated.

V7 passed the official validator at **0.25 s** and **0.5 s** per move, with timing-margin warnings. The tests establish a queen endgame improvement. Overall Elo remains unconfirmed.

## Run locally on Windows

Open PowerShell in the starter kit folder that contains `play_local.py`. The commands below use the team’s existing `ChessBotVenv` and assume both versioned files are in `my_bot`.

```powershell
$ChessBotPython = "$env:LOCALAPPDATA\ChessBotVenv\Scripts\python.exe"

& $ChessBotPython .\play_local.py --me ".\my_bot\bot v7.py" --vs ".\my_bot\bot v6.py" --games 16 --time 0.25 --seed 20261229 --pgn ".\v7_vs_v6.pgn"
```

To test the competition build against the organizer’s Level 2 bot:

```powershell
& $ChessBotPython .\play_local.py --me ".\my_bot\bot v6.py" --vs level2 --games 12 --time 0.25
```

[Official starter kit](https://github.com/amritas191106/chessbot-league-starter-kit)

## Validate a competition build

Put the chosen version in a submission folder named `submission`. Name the bot `bot.py` and include a short `README.md` describing the approach. Run the validator from the starter kit folder:

```powershell
& $ChessBotPython .\validate.py .\submission
```

The arena uses **Python 3.11**, **`chess` 1.11.2**, one CPU core, and a **256 MB** memory limit. The submitted `bot.py` must be at most **100 KB**. The round budgets are **0.25 s**, **0.5 s**, and **1.0 s** per move.
