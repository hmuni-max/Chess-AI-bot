"""Original search and evaluation for the ChessBot League referee."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import chess


PIECE_VALUES = (0, 100, 320, 335, 500, 950, 0)
PHASE_WEIGHTS = (0, 0, 1, 1, 2, 4, 0)
FULL_PHASE = 24
MATE = 100_000
INFINITY = MATE + 1
MAX_PLY = 128
MATE_THRESHOLD = MATE - MAX_PLY - 1
MAX_DEPTH = 48
GAME_PLY_LIMIT = 200
EXACT, LOWER, UPPER = range(3)
TABLE_SIZE = 8_192
MAX_CACHED_HISTORY = 16


def _square_bonuses(square: chess.Square) -> tuple[tuple[int, int], ...]:
    """Middlegame and endgame bonuses for each piece, from White's side."""
    file = chess.square_file(square)
    rank = chess.square_rank(square)
    centre = 14 - abs(2 * file - 7) - abs(2 * rank - 7)
    advance = max(0, rank - 1)
    sheltered_king = 28 if rank == 0 and file in (2, 6) else 0
    return (
        (0, 0),
        (6 * advance + 2 * centre, 3 * advance * advance + centre),
        (6 * centre - (10 if rank == 0 else 0), 4 * centre),
        (3 * centre + 3 * min(rank, 4), 3 * centre),
        (centre + (17 if rank == 6 else 0), 2 * centre + 2 * rank),
        (2 * centre - 5 * max(0, rank - 2), 3 * centre),
        (sheltered_king - 4 * centre - 10 * rank, 5 * centre),
    )


SQUARE_BONUSES = tuple(_square_bonuses(square) for square in chess.SQUARES)


ADJACENT_FILES = tuple(
    sum(chess.BB_FILES[j] for j in (i - 1, i + 1) if 0 <= j < 8)
    for i in range(8)
)


@lru_cache(maxsize=8192)
def _piece_score(piece: int, squares: int, mirror: int) -> tuple[int, int]:
    count = squares.bit_count()
    middle = end = count * PIECE_VALUES[piece]
    for square in chess.scan_forward(squares):
        mg, eg = SQUARE_BONUSES[square ^ mirror][piece]
        middle += mg
        end += eg
    if piece == chess.BISHOP and squares & chess.BB_LIGHT_SQUARES and squares & chess.BB_DARK_SQUARES:
        middle += 26
        end += 35
    return middle, end


@lru_cache(maxsize=4096)
def _pawn_structure(pawns: int, enemies: int, white: bool) -> tuple[int, int, int]:
    middle = end = passers = 0
    for file, file_mask in enumerate(chess.BB_FILES):
        column = pawns & file_mask
        if not column:
            continue
        count = column.bit_count()
        penalty = 13 * (count - 1) + (10 * count if not pawns & ADJACENT_FILES[file] else 0)
        middle -= penalty
        end -= penalty
        # Only the leading pawn on a file can collect the passer bonus.
        front = chess.msb(column) if white else chess.lsb(column)
        rank = chess.square_rank(front)
        ahead = (chess.BB_ALL << (8 * (rank + 1))) if white else ((1 << (8 * rank)) - 1)
        if not enemies & ahead & (file_mask | ADJACENT_FILES[file]):
            if 2 <= rank <= 5 or (white and rank == 6) or (not white and rank == 1):
                passers |= chess.BB_SQUARES[front]
            advance = rank if white else 7 - rank
            middle += 2 * advance * advance
            end += 4 * advance * advance
    return middle, end, passers


def _evaluate(board: chess.Board) -> int:
    score = _placement_score(
        board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings,
        board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK],
    )
    return (score if board.turn else -score) // FULL_PHASE


@lru_cache(maxsize=4096)
def _king_cover(king: int, friendly_pawns: int, white: bool) -> int:
    """Shelter matters on the edge as well as the centre in Chess960."""
    if not king:
        return 0
    square = chess.msb(king)
    adjacent = chess.BB_KING_ATTACKS[square]
    forward = chess.shift_up if white else chess.shift_down
    first = forward(chess.BB_SQUARES[square])
    shield = first | chess.shift_left(first) | chess.shift_right(first)
    return (14 * (shield & friendly_pawns).bit_count()
            + 5 * (forward(shield) & friendly_pawns).bit_count()
            + 3 * (adjacent & friendly_pawns).bit_count())


def _pawn_attacks(pawns: int, white: bool) -> int:
    if white:
        return chess.shift_up_left(pawns) | chess.shift_up_right(pawns)
    return chess.shift_down_left(pawns) | chess.shift_down_right(pawns)


@lru_cache(maxsize=2048)
def _bishop_space(bishops: int, blockers: int, friendly_pawns: int) -> int:
    score = 0
    for square in chess.scan_forward(bishops):
        rays = chess.BB_DIAG_ATTACKS[square][chess.BB_DIAG_MASKS[square] & blockers]
        score += 6 * min(9, (rays & ~friendly_pawns).bit_count())
    return score


@lru_cache(maxsize=4096)
def _placement_score(pawns: int, knights: int, bishops: int, rooks: int, queens: int,
                     kings: int, white: int, black: int) -> int:
    """Static score only. Legality and draw history are handled by the search."""
    wp, bp = pawns & white, pawns & black
    wm, we, white_passers = _pawn_structure(wp, bp, True)
    bm, be, black_passers = _pawn_structure(bp, wp, False)
    middle, end = wm - bm, we - be
    # Weight shelter by the opponent's ability to exploit an exposed king.
    for side, enemy, pawns_of_side, colour in ((white, black, wp, True), (black, white, bp, False)):
        heavy = (2 if queens & enemy else 0) + (rooks & enemy).bit_count()
        # Penalise exposed files near the king and pawn-controlled development exits.
        occupancy = white | black
        sign = 1 if colour else -1
        opposing_pawns = bp if colour else wp
        pawn_danger = _pawn_attacks(opposing_pawns, not colour)
        for square in chess.scan_forward(knights & side):
            exits = chess.BB_KNIGHT_ATTACKS[square] & ~side & ~pawn_danger
            middle += sign * (4 * min(5, exits.bit_count()) + 3 * (exits & chess.BB_CENTER).bit_count())
        middle += sign * (24 * (pawns_of_side & chess.BB_CENTER).bit_count()
                          + 7 * (_pawn_attacks(pawns_of_side, colour) & chess.BB_CENTER).bit_count())
        middle += sign * _bishop_space(bishops & side, wp | bp, pawns_of_side)
        if heavy and kings & side:
            king = chess.msb(kings & side)
            sight = (chess.BB_DIAG_ATTACKS[king][chess.BB_DIAG_MASKS[king] & occupancy]
                     | chess.BB_FILE_ATTACKS[king][chess.BB_FILE_MASKS[king] & occupancy])
            middle -= sign * min(heavy, 3) * min(8, (sight & ~side).bit_count())
            if not chess.BB_FILES[chess.square_file(king)] & pawns_of_side:
                middle -= sign * 8 * heavy
        if heavy:
            shelter = _king_cover(kings & side, pawns_of_side, colour)
            middle += (1 if colour else -1) * (min(heavy, 3) * shelter // 3)
    phase = 0
    masks = (pawns, knights, bishops, rooks, queens, kings)
    for piece, mask in enumerate(masks, start=1):
        phase += mask.bit_count() * PHASE_WEIGHTS[piece]
        wm, we = _piece_score(piece, mask & white, 0)
        bm, be = _piece_score(piece, mask & black, 56)
        middle += wm - bm
        end += we - be
    # In sparse endings, judge who can occupy the square in front of a passer.
    if phase <= 10 and (white_passers or black_passers) and kings & white and kings & black:
        wk, bk = chess.msb(kings & white), chess.msb(kings & black)
        for passed, step, sign in ((white_passers, 8, 1), (black_passers, -8, -1)):
            for square in chess.scan_forward(passed):
                target = square + step
                advantage = chess.square_distance(bk, target) - chess.square_distance(wk, target)
                end += 7 * advantage
                if (white | black) & chess.BB_SQUARES[target]:
                    end -= sign * 18
    phase = min(phase, FULL_PHASE)
    return middle * phase + end * (FULL_PHASE - phase)


class _SearchStopped(Exception):
    """The current iteration cannot finish within the search limits."""


@dataclass(frozen=True, slots=True)
class _History:
    key: tuple
    previous: _History | None
    length: int


@dataclass(slots=True)
class _CacheEntry:
    key: tuple
    move: chess.Move
    score: int
    depth: int
    bound: int
    halfmoves: int
    game_ply: int
    history: _History | None
    generation: int


# The referee starts a new process for each game. Each slot holds one entry.
_CACHE: list[_CacheEntry | None] = [None] * TABLE_SIZE
_generation = 0


def _position_key(board: chess.Board) -> tuple:
    # The arena pins chess 1.11.2. Its key handles Chess960 castling rights
    # and includes an en-passant square only when the capture is legal.
    return (board.chess960, *board._transposition_key())


def _mate_offset(score: int, offset: int) -> int:
    if score >= MATE_THRESHOLD:
        return score + offset
    if score <= -MATE_THRESHOLD:
        return score - offset
    return score


# Signed estimates of whether searching a quiet move will cause a beta cutoff.
# The referee starts a fresh process for each game, so both colours start neutral.
_CUTOFF_ESTIMATES = ([0.0] * 4096, [0.0] * 4096)


def _observe_quiet(estimates: list[float], move: chess.Move, cutoff: bool) -> None:
    index = move.from_square * 64 + move.to_square
    target = 64.0 if cutoff else -64.0
    estimates[index] += (target - estimates[index]) / 8.0


def _ordered(
    board: chess.Board, moves: list[chess.Move], preferred: chess.Move | None = None,
    killer: chess.Move | None = None, estimates: list[float] | None = None,
    reply: chess.Move | None = None,
) -> list[chess.Move]:
    if len(moves) < 2:
        return moves

    def priority(move: chess.Move) -> float:
        if move == preferred:
            return MATE
        score = 10_000 + PIECE_VALUES[move.promotion] if move.promotion else 0
        if board.is_capture(move):
            victim = board.piece_type_at(move.to_square) or chess.PAWN
            attacker = board.piece_type_at(move.from_square) or 0
            score += 1_000 + 10 * PIECE_VALUES[victim] - PIECE_VALUES[attacker]
        if score:
            return score
        if move == killer:
            return 800
        if move == reply:
            return 700
        if board.is_castling(move):
            return 0
        piece = board.piece_type_at(move.from_square)
        if piece is None:  # A drop under variant rules.
            return 0
        mirror = 0 if board.turn else 56
        learned = estimates[move.from_square * 64 + move.to_square] if estimates is not None else 0
        return (learned + SQUARE_BONUSES[move.to_square ^ mirror][piece][0]
                - SQUARE_BONUSES[move.from_square ^ mirror][piece][0])

    return sorted(moves, key=priority, reverse=True)


def _forcing_checks(board: chess.Board, deadline: float | None = None):
    """Generate checking moves, including discovered checks and special moves."""
    king = board.king(not board.turn)
    if king is None:
        return
    occupied = board.occupied
    targets = (chess.BB_KNIGHT_ATTACKS[king] | chess.BB_PAWN_ATTACKS[not board.turn][king]
               | chess.BB_DIAG_ATTACKS[king][chess.BB_DIAG_MASKS[king] & occupied]
               | chess.BB_RANK_ATTACKS[king][chess.BB_RANK_MASKS[king] & occupied]
               | chess.BB_FILE_ATTACKS[king][chess.BB_FILE_MASKS[king] & occupied])
    # A discovered check, a castle, en passant or promotion can check from
    # outside the direct attack masks. In those positions use the general path.
    sliders = board.rooks | board.bishops | board.queens
    exposed_sliders = board.attackers_mask(board.turn, king, board.occupied_co[not board.turn]) & sliders
    promotion_rank = chess.BB_RANK_7 if board.turn else chess.BB_RANK_2
    special = (exposed_sliders or board.ep_square is not None or board.has_castling_rights(board.turn)
               or board.pawns & board.occupied_co[board.turn] & promotion_rank)
    for move in board.generate_legal_moves(to_mask=chess.BB_ALL if special else targets):
        if deadline is not None and perf_counter() >= deadline:
            raise _SearchStopped
        if board.gives_check(move):
            yield move


def _checking_mate(board: chess.Board, turns: int, deadline: float, first_check: chess.Move | None = None) -> chess.Move | None:
    """Prove a checking mate against every legal evasion, within a time budget."""
    if perf_counter() >= deadline:
        raise _SearchStopped
    if board.ply() >= GAME_PLY_LIMIT or board.is_fifty_moves() or board.is_repetition(3):
        return None
    if first_check is None:
        checks = _forcing_checks(board, deadline)
    elif board.is_legal(first_check) and board.gives_check(first_check):
        checks = (first_check,)
    else:
        return None
    for check in checks:
        if perf_counter() >= deadline:
            raise _SearchStopped
        board.push(check)
        try:
            replies = iter(board.legal_moves)
            first = next(replies, None)
            if first is None:
                return check
            if turns == 1 or board.ply() >= GAME_PLY_LIMIT or board.is_repetition(3) or board.is_fifty_moves():
                continue
            evasions = [first, *replies]
            # Wide attacks are expensive to prove. Skipping one cannot create a false mate.
            if len(evasions) > 3:
                continue
            for reply in evasions:
                board.push(reply)
                try:
                    forced = _checking_mate(board, turns - 1, deadline)
                finally:
                    board.pop()
                if not forced:
                    break
            else:
                return check
        finally:
            board.pop()
    return None


def _exposed_to_mate(board, move, turns, deadline, first_check=None):
    board.push(move)
    try:
        return _checking_mate(board, turns, deadline, first_check)
    finally:
        board.pop()


def _safe_fallback(board, ranked, deadline):
    """Keep the first screened alternative and drop already refuted moves."""
    for index, move in enumerate(ranked):
        if perf_counter() >= deadline:
            return move, ranked[index:]
        try:
            if not _exposed_to_mate(board, move, 1, deadline):
                return move, ranked[index:]
        except _SearchStopped:
            return move, ranked[index:]
    return ranked[0], ranked


def _survivors(board, moves, threat, deadline):
    survivors = []
    for index, move in enumerate(moves):
        if perf_counter() >= deadline:
            return survivors + moves[index:]
        try:
            if not _exposed_to_mate(board, move, 3, deadline, threat):
                survivors.append(move)
        except _SearchStopped:
            return survivors + moves[index:]
    return survivors


def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    """Return a move from the referee's legal moves within a budget in seconds."""
    started = perf_counter()
    legal_moves = iter(board.legal_moves)
    fallback = next(legal_moves, None)
    if fallback is None:
        raise ValueError("The referee requested a move in a position with no legal moves.")

    # Reserve time for board reconstruction and IPC in the arena worker.
    budget = max(0.0, time_limit)
    # On short clocks, protect against worker scheduling and replay overhead.
    # Keep the original search allocation for the longer league rounds.
    deadline = started + min(0.75 * budget, max(0.66 * budget, budget - 0.085))
    rescue_deadline = started + min(0.85 * budget, max(0.72 * budget, budget - 0.070))
    if perf_counter() >= deadline:
        return fallback
    moves = [fallback, *legal_moves]
    if len(moves) == 1:
        return fallback

    global _generation
    _generation += 1
    search = _Search(board, deadline, _generation)
    best = fallback
    try:
        history = search.load_history()
        if history is not None:
            cached = _CACHE[hash(history.key) & (TABLE_SIZE - 1)]
            if cached is not None and cached.key == history.key and cached.move in moves:
                best = cached.move
        if search.standard:
            ranked = _ordered(board, moves, best)
            safety_deadline = min(deadline, started + 0.07 * time_limit)
            best, moves = _safe_fallback(board, ranked, safety_deadline)
        verified = set()
        stable_depths = 0
        depth = 0
        while depth < MAX_DEPTH:
            depth += 1
            previous = best
            best, score = search.root(moves, depth, best, history)
            if search.standard and best not in verified and len(moves) > 1:
                try:
                    danger = _exposed_to_mate(board, best, 3, min(deadline, perf_counter() + 0.06 * time_limit))
                except _SearchStopped:
                    danger = False
                else:
                    verified.add(best)
                if danger:
                    moves.remove(best)
                    # The same forcing check frequently refutes several root moves.
                    # Eliminate only alternatives for which the full proof succeeds.
                    proof_deadline = min(deadline, perf_counter() + 0.14 * time_limit)
                    moves = _survivors(board, moves, danger, proof_deadline) or moves
                    best, moves = _safe_fallback(board, moves, deadline)
                    depth = 0
                    stable_depths = 0
                    continue
            stable_depths = stable_depths + 1 if best == previous else 0
            if (depth >= 3 and stable_depths >= 2
                    and perf_counter() - started >= 0.48 * time_limit):
                break
            if abs(score) >= MATE_THRESHOLD:
                break
    except _SearchStopped:
        pass
    # A forcing-mate probe can run out of time before reaching a simple
    # checking reply. Give the actual return choice a fresh, one-ply screen.
    if search.standard and perf_counter() < rescue_deadline:
        try:
            reply = _exposed_to_mate(board, best, 1, rescue_deadline)
            if reply:
                for alternative in _ordered(board, list(board.legal_moves)):
                    if perf_counter() >= rescue_deadline:
                        break
                    if alternative != best and not _exposed_to_mate(board, alternative, 1, rescue_deadline):
                        return alternative
        except _SearchStopped:
            pass
    return best


class _Search:
    def __init__(self, board: chess.Board, deadline: float, generation: int) -> None:
        self.board = board
        self.deadline = deadline
        self.capture_depth = 4
        self.generation = generation
        # An unknown variant may have extra state affecting game outcomes.
        self.standard = type(board) is chess.Board
        self.repetitions: Counter[tuple] = Counter()
        self.killers: list[chess.Move | None] = [None] * MAX_PLY
        self.root_order = {}
        self.replies: dict[chess.Move, chess.Move] = {}
        self.perpetuals: dict[chess.Move, bool] = {}

    def _check_time(self) -> None:
        if perf_counter() >= self.deadline:
            raise _SearchStopped

    def load_history(self) -> _History | None:
        if not self.standard:
            return None
        self._check_time()
        board = self.board.copy(stack=min(self.board.halfmove_clock, len(self.board.move_stack)))
        keys = [_position_key(board)]
        while board.move_stack:
            self._check_time()
            move = board.pop()
            if board.is_irreversible(move):
                break
            keys.append(_position_key(board))
        self.repetitions.update(keys)
        history = _History(keys[-1], None, 1)
        for key in reversed(keys[:-1]):
            history = _History(key, history, history.length + 1)
        return history

    def _push(self, move: chess.Move, history: _History | None) -> _History | None:
        self._check_time()
        board = self.board
        if history is None:
            board.push(move)
            return None
        rights = board.castling_rights
        board.push(move)
        key = _position_key(board)
        # Captures, pawn advances, lost castling rights and expired legal
        # en passant all prevent a return to the parent position.
        previous = history if (board.halfmove_clock and board.castling_rights == rights
                               and history.key[-1] is None) else None
        self.repetitions[key] += 1
        return _History(key, previous, 1 if previous is None else previous.length + 1)

    def _pop(self, history: _History | None) -> None:
        if history is not None:
            key = history.key
            if self.repetitions[key] == 1:
                del self.repetitions[key]
            else:
                self.repetitions[key] -= 1
        self.board.pop()

    def _variant_score(self, ply: int) -> int | None:
        board = self.board
        outcome = board.outcome()
        if outcome is not None:
            if outcome.winner is None:
                return 0
            return MATE - ply if outcome.winner == board.turn else -MATE + ply
        if board.ply() >= GAME_PLY_LIMIT or board.is_fifty_moves() or board.is_repetition(3):
            return 0
        return None

    def _standard_draw(self, history: _History) -> bool:
        board = self.board
        return (
            board.ply() >= GAME_PLY_LIMIT
            or board.is_insufficient_material()
            or board.is_fifty_moves()
            or (self.repetitions[history.key] >= 3 and board.is_repetition(3))
        )

    def _forced_check_cycle(self, seen: set, budget: list[int]) -> bool:
        """Prove a repeatable series of heavy-piece checks with forced replies."""
        self._check_time()
        board = self.board
        key = _position_key(board)
        if key in seen:
            return True
        if budget[0] <= 0 or len(seen) >= 5:
            return False
        budget[0] -= 1
        king = board.king(not board.turn)
        if king is None:
            return False
        occupied = board.occupied
        straight = (chess.BB_RANK_ATTACKS[king][chess.BB_RANK_MASKS[king] & occupied]
                    | chess.BB_FILE_ATTACKS[king][chess.BB_FILE_MASKS[king] & occupied])
        diagonal = chess.BB_DIAG_ATTACKS[king][chess.BB_DIAG_MASKS[king] & occupied]
        seen.add(key)
        try:
            for pieces, targets in ((board.queens, straight | diagonal), (board.rooks, straight)):
                for check in board.generate_legal_moves(pieces & board.occupied_co[board.turn], targets):
                    board.push(check)
                    try:
                        if not board.is_check():
                            continue
                        replies = iter(board.legal_moves)
                        only = next(replies, None)
                        if only is None or next(replies, None) is not None:
                            continue
                        board.push(only)
                        try:
                            if self._forced_check_cycle(seen, budget):
                                return True
                        finally:
                            board.pop()
                    finally:
                        board.pop()
        finally:
            seen.remove(key)
        return False

    def root(
        self, moves: list[chess.Move], depth: int, preferred: chess.Move,
        history: _History | None,
    ) -> tuple[chess.Move, int]:
        self.capture_depth = 1 if depth == 1 else 4
        best_move, alpha = preferred, -INFINITY
        ordered = _ordered(self.board, moves, preferred)
        if self.root_order:
            ordered.sort(key=lambda m: (m == preferred, self.root_order.get(m, -INFINITY)), reverse=True)
        allow_reduction = self.standard and not self.board.is_check()
        scores = {}
        for index, move in enumerate(ordered):
            child = self._push(move, history)
            try:
                # A twofold return discounts only a favourable finite score.
                # Search with a full window for these rare moves so the discount
                # is never applied to a bound as though it were an exact score.
                repeated = child is not None and self.repetitions[child.key] >= 2
                limit = INFINITY if repeated else -alpha
                # Probe late quiet alternatives cheaply; verify any challenger at full depth.
                reduced = (allow_reduction and index >= 5 and depth >= 2 and not repeated
                           and not move.promotion and self.board.halfmove_clock > 0
                           and not self.board.is_check() and alpha > -MATE_THRESHOLD)
                if reduced:
                    score = -self._negamax(depth - 2, -alpha - 1, -alpha, 1, child)
                if not reduced or score > alpha:
                    score = -self._negamax(depth - 1, -INFINITY, limit, 1, child)
                if (child is not None and depth >= 2 and alpha < score < MATE_THRESHOLD
                        and score > 80 and self.board.queens & self.board.occupied_co[self.board.turn]):
                    if move not in self.perpetuals:
                        self.perpetuals[move] = self._forced_check_cycle(set(), [8])
                    if self.perpetuals[move]:
                        score = 0
                if repeated and 0 < score < MATE_THRESHOLD:
                    score -= min(100, score // 2)
            finally:
                self._pop(child)
            scores[move] = score
            if score > alpha:
                best_move, alpha = move, score
                if score == MATE - 1:
                    break
        self.root_order = scores
        return best_move, alpha

    def _search_order(self, entry, ply):
        board = self.board
        first = entry.move if entry is not None else None
        if first is not None and board.is_legal(first):
            yield first
        moves = list(board.legal_moves)
        if first is not None and first in moves:
            moves.remove(first)
        estimates = _CUTOFF_ESTIMATES[board.turn] if self.standard else None
        reply = self.replies.get(board.peek()) if self.standard and board.move_stack else None
        yield from _ordered(board, moves, killer=self.killers[ply], estimates=estimates, reply=reply)

    def _negamax(
        self, depth: int, alpha: int, beta: int, ply: int, history: _History | None,
    ) -> int:
        if depth <= 0:
            return self._quiescence(alpha, beta, ply, self.capture_depth)
        self._check_time()
        board = self.board

        slot = 0
        entry = None
        if history is None:
            outcome = self._variant_score(ply)
            if outcome is not None:
                return outcome
        else:
            if self._standard_draw(history):
                return -MATE + ply if board.is_checkmate() else 0
            slot = hash(history.key) & (TABLE_SIZE - 1)
            stored = _CACHE[slot]
            if stored is not None and stored.key == history.key:
                entry = stored
                if (
                    entry.depth >= depth and entry.halfmoves == board.halfmove_clock
                    and entry.game_ply == board.ply()
                    and entry.history == history
                ):
                    score = _mate_offset(entry.score, -ply)
                    if (
                        entry.bound == EXACT
                        or (entry.bound == LOWER and score >= beta)
                        or (entry.bound == UPPER and score <= alpha)
                    ):
                        return score

        start_alpha = alpha
        best_score, best_move = -INFINITY, None
        reduce_quiet = self.standard and depth >= 2 and not board.is_check()
        for index, move in enumerate(self._search_order(entry, ply)):
            late_quiet = (reduce_quiet and index >= 6 and not move.promotion
                          and not board.is_capture(move) and not board.is_castling(move))
            child = self._push(move, history)
            try:
                if late_quiet and not board.is_check():
                    score = -self._negamax(depth - 2, -alpha - 1, -alpha, ply + 1, child)
                    if score > alpha:
                        score = -self._negamax(depth - 1, -beta, -alpha, ply + 1, child)
                else:
                    score = -self._negamax(depth - 1, -beta, -alpha, ply + 1, child)
            finally:
                self._pop(child)
            if score > best_score:
                best_score, best_move = score, move
            alpha = max(alpha, score)
            cutoff = alpha >= beta
            if (self.standard or cutoff) and not move.promotion and not board.is_capture(move):
                if self.standard and beta < INFINITY and not board.is_castling(move):
                    _observe_quiet(_CUTOFF_ESTIMATES[board.turn], move, cutoff)
                if cutoff:
                    self.killers[ply] = move
                    if self.standard and board.move_stack:
                        self.replies[board.peek()] = move
            if cutoff:
                break

        if best_move is None:
            return -MATE + ply if board.is_check() else 0
        if history is not None:
            self._store(slot, depth, best_score, best_move, start_alpha, beta, ply, history)
        return best_score

    def _store(
        self, slot: int, depth: int, score: int, move: chess.Move,
        alpha: int, beta: int, ply: int, history: _History,
    ) -> None:
        current = _CACHE[slot]
        if current is not None and current.generation == self.generation and current.depth > depth:
            return
        bound = UPPER if score <= alpha else LOWER if score >= beta else EXACT
        # Every entry can suggest a move. Cache scores only for short reversible
        # histories and reuse them only with an exact history and clock match.
        cached_history = history if history.length <= MAX_CACHED_HISTORY else None
        _CACHE[slot] = _CacheEntry(
            history.key, move, _mate_offset(score, ply), depth, bound,
            self.board.halfmove_clock, self.board.ply(), cached_history, self.generation,
        )

    def _quiescence(
        self, alpha: int, beta: int, ply: int, remaining: int = 4, recapture_square: int | None = None,
    ) -> int:
        self._check_time()
        board = self.board
        if not self.standard:
            # A set of forcing moves is rule-dependent. Use variant outcomes
            # and a static leaf score until the actual finals rules are known.
            outcome = self._variant_score(ply)
            return _evaluate(board) if outcome is None else outcome

        in_check = board.is_check()
        if in_check:
            moves = list(board.legal_moves)
            if not moves:
                return -MATE + ply
        elif not board.legal_moves:
            return 0
        # Tactical leaves never cache search scores. The board already holds the
        # full history; after a capture or pawn move repetition is impossible.
        if (board.ply() >= GAME_PLY_LIMIT or board.is_insufficient_material()
                or board.is_fifty_moves()
                or (board.halfmove_clock >= 8 and board.is_repetition(3))):
            return 0
        if ply >= MAX_PLY:
            raise _SearchStopped

        if in_check:
            best_score = -INFINITY
        else:
            best_score = _evaluate(board)
            if best_score >= beta or remaining < 0:
                return best_score
            promotion_rank = chess.BB_RANK_7 if board.turn else chess.BB_RANK_2
            promotion_pawns = board.pieces_mask(chess.PAWN, board.turn) & promotion_rank
            if remaining == 0 and recapture_square is None and not promotion_pawns:
                return best_score
            alpha = max(alpha, best_score)
            if remaining > 0:
                moves = list(board.generate_legal_captures())
                if promotion_pawns:
                    moves.extend(move for move in board.generate_legal_moves(from_mask=promotion_pawns)
                                 if move.promotion and not board.is_capture(move))
            else:
                # A promotion is as urgent as a recapture. Search each once,
                # even when the ordinary capture continuation has ended.
                targets = chess.BB_SQUARES[recapture_square] if recapture_square is not None else 0
                moves = list(board.generate_legal_captures(to_mask=targets)) if targets else []
                if promotion_pawns:
                    moves.extend(move for move in board.generate_legal_moves(from_mask=promotion_pawns)
                                 if move.promotion and not (targets & chess.BB_SQUARES[move.to_square]
                                                            and board.is_capture(move)))

        for move in _ordered(board, moves):
            target = move.to_square if remaining == 1 and board.is_capture(move) else None
            board.push(move)
            try:
                score = -self._quiescence(-beta, -alpha, ply + 1, remaining - 1, target)
            finally:
                board.pop()
            best_score = max(best_score, score)
            alpha = max(alpha, score)
            if alpha >= beta:
                break
        return best_score
