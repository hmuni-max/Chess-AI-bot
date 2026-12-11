# Chess960 bot v7

The bot uses iterative deepening, alpha-beta search with principal variation search, a bounded transposition table, and tactical search at the leaves. Its evaluation combines material, piece placement, pawn structure, and king shelter. Move generation and terminal outcomes use python-chess, and the bot always starts with a legal fallback.

When the bot starts a turn with a king and a queen against a lone king under standard Chess960 rules, the search rewards restricting the defending king's space and bringing its own king close enough to support the queen. This evaluation uses a separate cache so it cannot reuse position scores computed with the regular evaluator. The weights come from classical self-play endgame tests and are written directly in `bot.py`.
