import os
import glob
import random
import shutil
import chess
import chess.pgn
import chess.engine
from pathlib import Path
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

# ==========================================
# CONFIGURATION
# ==========================================
# Set explicit path if stockfish is not in your system PATH
# Windows example: r"C:\tools\stockfish\stockfish-windows-x86-64-avx2.exe"
# macOS Homebrew example: "/opt/homebrew/bin/stockfish"
STOCKFISH_PATH = "/opt/homebrew/bin/stockfish"
PGN_DIR = Path("pgns")
PGN_DIR.mkdir(exist_ok=True)

ANALYSIS_DEPTH = 16       # Search depth for grading positions
TOP_MOVES_COUNT = 5       # Number of MultiPV candidate lines
ACCEPTABLE_CPL = 25       # Moves within 0.25 pawns of #1 count as "Best/Valid"

app = FastAPI(title="Positional Chess Trainer")
app.mount("/static", StaticFiles(directory="static"), name="static")

engine: Optional[chess.engine.SimpleEngine] = None


def get_engine() -> chess.engine.SimpleEngine:
    global engine
    if engine is None:
        if not os.path.exists(STOCKFISH_PATH) and shutil.which(STOCKFISH_PATH) is None:
            raise RuntimeError(
                f"Stockfish binary not found at '{STOCKFISH_PATH}'. "
                "Update STOCKFISH_PATH in app.py."
            )
        engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
        # Optional: tune threads/hash for your machine
        engine.configure({"Threads": 2, "Hash": 128})
    return engine


@app.on_event("shutdown")
def shutdown_event():
    global engine
    if engine is not None:
        engine.quit()


def score_to_cp(score: chess.engine.PovScore, turn: chess.Color) -> int:
    """Convert PovScore to centipawns from the side-to-move's perspective."""
    pov = score.pov(turn)
    if pov.is_mate():
        mate_in = pov.mate()
        return 10000 - abs(mate_in) * 10 if mate_in > 0 else -10000 + abs(mate_in) * 10
    return pov.score()


def format_score(score: chess.engine.PovScore, turn: chess.Color) -> str:
    pov = score.pov(turn)
    if pov.is_mate():
        return f"M{pov.mate()}"
    cp = pov.score() / 100.0
    return f"{cp:+.2f}"


def generate_pgn_position() -> Optional[Dict[str, Any]]:
    pgn_files = list(PGN_DIR.glob("*.pgn"))
    if not pgn_files:
        return None

    eng = get_engine()
    for _ in range(15):
        chosen_file = random.choice(pgn_files)
        file_size = chosen_file.stat().st_size
        if file_size == 0:
            continue

        with open(chosen_file, "r", encoding="utf-8", errors="ignore") as f:
            if file_size > 50_000:
                f.seek(random.randint(0, file_size - 50_000))
                while True:
                    offset = f.tell()
                    line = f.readline()
                    if not line:
                        break
                    if line.startswith("[Event "):
                        f.seek(offset)
                        break

            game = chess.pgn.read_game(f)
            if game is None:
                continue

            moves = list(game.mainline_moves())
            if len(moves) < 24:
                continue

            target_ply = random.randint(16, max(18, len(moves) - 6))
            board = game.board()
            for move in moves[:target_ply]:
                board.push(move)

            if board.is_game_over():
                continue

            info = eng.analyse(board, chess.engine.Limit(depth=10))
            cp = score_to_cp(info["score"], board.turn)
            if -220 <= cp <= 220:
                white = game.headers.get("White", "Unknown")
                black = game.headers.get("Black", "Unknown")
                event = game.headers.get("Event", chosen_file.stem)
                return {
                    "fen": board.fen(),
                    "white": white,
                    "black": black,
                    "subtitle": f"{event} - Move {board.fullmove_number}"
                }
    return None


def generate_selfplay_position() -> Dict[str, Any]:
    """Generate an organic middlegame position via weighted MultiPV playouts."""
    eng = get_engine()
    board = chess.Board()
    target_plies = random.randint(18, 34)

    for _ in range(target_plies):
        if board.is_game_over():
            break
        infos = eng.analyse(board, chess.engine.Limit(depth=8), multipv=4)
        candidates = []
        weights = []
        best_cp = score_to_cp(infos[0]["score"], board.turn)

        for item in infos:
            mv = item["pv"][0]
            cp = score_to_cp(item["score"], board.turn)
            loss = max(0, best_cp - cp)
            if loss <= 45:
                candidates.append(mv)
                weights.append(max(1, 50 - loss))

        if not candidates:
            break
        chosen = random.choices(candidates, weights=weights, k=1)[0]
        board.push(chosen)

    return {
        "fen": board.fen(),
        "white": "Stockfish Playout",
        "black": "MultiPV Weighted",
        "subtitle": f"Engine Game - Move {board.fullmove_number}"
    }


def analyze_position(fen: str) -> Dict[str, Any]:
    board = chess.Board(fen)
    eng = get_engine()
    infos = eng.analyse(
        board,
        chess.engine.Limit(depth=ANALYSIS_DEPTH),
        multipv=TOP_MOVES_COUNT
    )

    top_moves = []
    for item in infos:
        pv = item.get("pv", [])
        if not pv:
            continue
        move = pv[0]
        san = board.san(move)
        # Build short continuation line in SAN
        temp_board = board.copy()
        line_sans = []
        for m in pv[:5]:
            line_sans.append(temp_board.san(m))
            temp_board.push(m)

        top_moves.append({
            "uci": move.uci(),
            "san": san,
            "cp": score_to_cp(item["score"], board.turn),
            "eval_str": format_score(item["score"], board.turn),
            "line": " ".join(line_sans)
        })

    return {
        "fen": fen,
        "turn": "white" if board.turn == chess.WHITE else "black",
        "top_moves": top_moves
    }


# ==========================================
# API ENDPOINTS
# ==========================================

class EvaluateMoveRequest(BaseModel):
    fen: str
    move_uci: str
    attempt: int


@app.get("/")
def serve_ui():
    return FileResponse("static/index.html")


@app.get("/api/status")
def status():
    pgn_files = [p.name for p in PGN_DIR.glob("*.pgn")]
    return {
        "pgn_count": len(pgn_files),
        "pgn_files": pgn_files,
        "acceptable_cpl": ACCEPTABLE_CPL
    }


@app.get("/api/position")
def new_position(mode: str = "auto"):
    try:
        pos = None
        if mode in ("auto", "pgn"):
            pos = generate_pgn_position()
            if pos is None and mode == "pgn":
                raise HTTPException(
                    status_code=400,
                    detail="No valid PGN files found in ./pgns/ folder."
                )

        if pos is None:
            pos = generate_selfplay_position()

        board = chess.Board(pos["fen"])
        analysis = analyze_position(pos["fen"])
        return {
            "fen": pos["fen"],
            "white": pos["white"],
            "black": pos["black"],
            "subtitle": pos["subtitle"],
            "turn": analysis["turn"],
            "legal_moves": [m.uci() for m in board.legal_moves],
            "best_eval": analysis["top_moves"][0]["eval_str"] if analysis["top_moves"] else "0.00"
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/evaluate")
def evaluate_move(req: EvaluateMoveRequest):
    try:
        board = chess.Board(req.fen)
        user_move = chess.Move.from_uci(req.move_uci)
        if user_move not in board.legal_moves:
            raise HTTPException(status_code=400, detail="Illegal move.")

        user_san = board.san(user_move)
        analysis = analyze_position(req.fen)
        top_moves = analysis["top_moves"]
        best_cp = top_moves[0]["cp"]

        # Check if user's move is already in the MultiPV top list
        matched = next((m for m in top_moves if m["uci"] == req.move_uci), None)

        if matched:
            user_cp = matched["cp"]
            user_eval_str = matched["eval_str"]
            user_line = matched["line"]
        else:
            # Evaluate user's specific move directly and capture its continuation
            eng = get_engine()
            board.push(user_move)
            info = eng.analyse(board, chess.engine.Limit(depth=ANALYSIS_DEPTH - 1))
            user_cp = -score_to_cp(info["score"], board.turn)
            user_eval_str = format_score(info["score"], not board.turn)

            line_sans = [user_san]
            temp_board = board.copy()
            for m in info.get("pv", [])[:4]:
                line_sans.append(temp_board.san(m))
                temp_board.push(m)
            user_line = " ".join(line_sans)

        cpl = max(0, best_cp - user_cp)
        is_success = (req.move_uci == top_moves[0]["uci"]) or (cpl <= ACCEPTABLE_CPL)

        if cpl == 0 or req.move_uci == top_moves[0]["uci"]:
            verdict = "Top Engine Move!"
        elif cpl <= ACCEPTABLE_CPL:
            verdict = f"Strong Positional Choice ({cpl} CPL)"
        elif cpl <= 60:
            verdict = f"Playable, but slightly imprecise ({cpl} CPL)"
        elif cpl <= 130:
            verdict = f"Inaccuracy ({cpl} CPL)"
        else:
            verdict = f"Mistake / Blunder ({cpl} CPL)"

        reveal = is_success or (req.attempt >= 5)

        return {
            "success": is_success,
            "reveal": reveal,
            "user_san": user_san,
            "user_eval": user_eval_str,
            "user_line": user_line,
            "cpl": cpl,
            "verdict": verdict,
            "attempt": req.attempt,
            "top_moves": top_moves if reveal else []
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/reveal")
def reveal_solution(fen: str):
    analysis = analyze_position(fen)
    return {"top_moves": analysis["top_moves"]}