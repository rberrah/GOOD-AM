"""make_f1_transfers.py du moteur, INCHANGÉ, appelé tel quel, sauf un point : une source dont la
découverte n'a rien écrit (PySR planté à l'export sympy, modes F1bp_r02 et F1e_r13, 11/11) est
comptée sans candidate au lieu d'arrêter tout le scénario (FileNotFoundError, apres 1751353).
Lancé depuis le worktree moteur, comme l'appel qu'il remplace. clinical_use=false · research_poc_only=true"""
import sys
sys.path.insert(0, "scripts/pillar_b")
import make_f1_transfers as m  # noqa: E402

_orig = m.best_candidate


def best_candidate(d, param):
    if not (d / f"NNPYSR_CANDIDATES_{param}.json").exists():
        print(f"SOURCE SANS DÉCOUVERTE (plantage PySR) : {d.name}", file=sys.stderr)
        return None
    return _orig(d, param)


m.best_candidate = best_candidate
raise SystemExit(m.main())
