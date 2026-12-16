"""Plain-English rendering of the engine's French messages, for what the interface SHOWS.

Rules:
- A message is translated only if it matches a pattern below. Each translation follows the
  engine's own wording; it adds no meaning. Codes such as ``adjudicator_agrees_bic`` or
  ``full_km_si_converge`` are kept verbatim.
- When GOOD AM adds context, the context goes in ``note`` and is labelled "GOOD AM note". It is
  never mixed into the translation.
- An unknown message is returned unchanged with ``known=False``, and the interface marks it
  "untranslated".
- The original text always stays in run.log and model_state.json, and the interface shows it on
  demand.

The patterns come from the messages printed by run_all.jl and from those seen in measured runs.
They describe the engine at tag pillar-b-paper-v1.6.8. Research use only (clinical_use=false).
"""
from __future__ import annotations

import re

N = r"-?[0-9][0-9.eE+-]*"            # a number as the engine prints it
S = r"[^\s·]+"                        # one token without spaces or the "·" separator

# Line 8 of M3 and M6 (a final model is never worse than the model the stage received): printed as a
# stage line and kept as a warning, with the same body.
_M3_LINE8 = (rf"le modèle de covariables ajusté ENSEMBLE \((?P<nm>.*?)\) rend un BIC de (?P<b1>{N}), PIRE que son "
             rf"modèle de départ \((?P<b2>\S+) — reçu de M2 : (?P<b3>\S+) · référence \(c1\) : (?P<b4>[^)\s]+)\)\. "
             r"Les effets passaient chacun leur seuil ; l'ajustement JOINT, non\. Le modèle de base est retenu\.$")
_M3_LINE8_EN = ("the covariate model fitted TOGETHER ({nm}) gives a BIC of {b1}, WORSE than its starting model ({b2} — "
                "received from M2: {b3} · reference (c1): {b4}). Each effect passed its own threshold; the JOINT fit "
                "did not. The base model is retained.")
_M6_LINE8 = (rf"les formes retenues ajustées ENSEMBLE \((?P<nm>.*?)\) rendent un BIC de (?P<b1>{N}), PIRE que le "
             rf"modèle REÇU de M3 \((?P<b2>{N})\)\. Cet étage n'applique RIEN : le modèle de M3, covariables "
             rf"comprises, est conservé tel quel\. \(La base de criblage de M6, sans covariable, vaut (?P<b3>\S+) et "
             r"n'est PAS le repli\.\)$")
_M6_LINE8_EN = ("the retained shapes fitted TOGETHER ({nm}) give a BIC of {b1}, WORSE than the model RECEIVED from M3 "
                "({b2}). This stage applies NOTHING: the M3 model, covariates included, is kept as it is. (The "
                "screening base of M6, without covariates, is {b3} and is NOT the fallback.)")

# (id, regex, English template, optional GOOD AM note)
_LINES = [
    ("units", rf"^\[unités\] DV ×(?P<f>{N}) → mg/L\s+\(unité : (?P<u>[^,]*), source du facteur : (?P<src>[^)]*)\)$",
     "Units: DV ×{f} → mg/L (unit: {u}; source of the factor: {src})", None),
    ("resumed", r"^\[(?P<st>M\d+)\] ⏩ repris du point de reprise$",
     "{st}: resumed from its checkpoint (not recomputed)", None),
    ("resume_done", r"^\[reprise\] étapes déjà franchies, non rejouées : (?P<l>.*)$",
     "Resume: stages already completed, not replayed: {l}", None),
    ("m0", rf"^\[M0\] (?P<s>{S}) · qualité des données = (?P<q>{S}) · BIC (?P<b>{N})$",
     "M0: base model {s} · data quality = {q} · BIC {b}", None),
    ("m1_route", r"^\[M1\] voie d'administration : (?P<v>\S*) · origine (?P<o>\S+) · treillis de (?P<n>\d+) structure\(s\)$",
     "M1: route of administration: {v} (origin: {o}) · lattice of {n} structure(s)", None),
    ("m1_expo", rf"^\[M1\] exposition normalisée : (?P<n>\d+) trait\(s\) · pente AUC/dose = (?P<p>{N})$",
     "M1: normalised exposure: {n} feature(s) · AUC/dose slope = {p}", None),
    ("m1_rank", r"^\[M1\] (?P<n>\d+) candidats disponibles · tête = (?P<h>\S+)$",
     "M1: {n} candidates available · ranked first: {h}", None),
    ("m2_inc0", r"^\[M2\] SORTANT \(base de M0, hors budget\) : (?P<s>\S+)$",
     "M2: incumbent ('sortant', the M0 base, outside the candidate budget): {s}", None),
    ("m2_inc", rf"^\[M2\] SORTANT : (?P<s>{S}) · BIC (?P<b>{N}) · (?P<c>convergé|non convergé) · IIV (?P<i>{S})$",
     "M2: incumbent {s} · BIC {b} · {c} · IIV level {i}", None),
    ("m2_start", rf"^\[M2\] candidat (?P<k>\d+)/(?P<n>\d+)(?P<x> \(prolongation \d+/\d+\))? : (?P<s>{S}) · départ t\+(?P<t>\d+) s$",
     "M2: candidate {k} of {n}{x}: {s} · started at t+{t} s", None),
    ("m2_res", rf"^\[M2\] candidat (?P<k>\d+)/(?P<n>\d+)(?P<x> \(prolongation \d+/\d+\))? : (?P<s>{S}) · BIC (?P<b>{N}) · (?P<c>convergé|non convergé) · IIV (?P<i>{S}) · (?P<a>inadmissible|ADMISSIBLE) · (?P<t>{N}) s$",
     "M2: candidate {k} of {n}{x}: {s} · BIC {b} · {c} · IIV level {i} · {a} · {t} s",
     "GOOD AM note: the reasons for '(in)admissible' are in the 'motifs' column of out/M2_candidates.csv."),
    ("m2_fail", rf"^\[M2\] candidat (?P<k>\d+)/(?P<n>\d+)(?P<x> \(prolongation \d+/\d+\))? : (?P<s>{S}) · ÉCHEC · (?P<t>{N}) s$",
     "M2: candidate {k} of {n}{x}: {s} · FAILED · {t} s", None),
    ("m2_notev", rf"^\[M2\] candidat (?P<s>{S}) : NON ÉVALUÉ DANS LE BUDGET après (?P<t>{N}) s — exclu de l'arbitrage du BIC$",
     "M2: candidate {s}: NOT EVALUATED within the budget after {t} s — excluded from the BIC arbitration", None),
    ("m2_cut", rf"^\[M2\] candidat (?P<s>{S}) : coupé par l'horloge après (?P<t>{N}) s \(budget (?P<b>{N}) s\) — REPRISE avec (?P<r>{N}) s$",
     "M2: candidate {s}: cut by the clock after {t} s (budget {b} s) — RETRY with {r} s", None),
    ("m2_ext", r"^\[M2\] BUDGET ÉPUISÉ SANS AUCUN CANDIDAT ADMISSIBLE — prolongation jusqu'au premier admissible, plafond (?P<n>\d+)$",
     "M2: candidate budget used up WITHOUT ANY ADMISSIBLE CANDIDATE — extending until the first admissible one, at most {n} more", None),
    ("m2_km", rf"^\[M2\] (?P<s>{S}) : η_Km écarté · NON ÉVALUÉE dans le budget par candidat \((?P<b>{N}) s\) — un BIC tronqué n'est pas comparable à celui d'une optimisation convergée · ΔBIC n/a · (?P<t>{N}) s$",
     "M2: {s}: η on Km set aside · NOT EVALUATED within the per-candidate budget ({b} s) — a truncated BIC is not comparable to that of a converged optimisation · ΔBIC n/a · {t} s", None),
    ("m2_km_kept", rf"^\[M2\] (?P<s>{S}) : η_Km RETENU · convergé ET améliore le BIC : η_Km retenu · ΔBIC (?P<d>{N}) · (?P<t>{N}) s$",
     "M2: {s}: η on Km RETAINED · converged AND improves the BIC: η on Km retained · ΔBIC {d} · {t} s", None),
    ("m2_km_lost", rf"^\[M2\] (?P<s>{S}) : η_Km écarté · (?P<m>ajustement avec η_Km échoué|non convergé — c'est le cas ATTENDU \(7/16 mesuré\)|convergé mais n'améliore pas le BIC) · ΔBIC (?P<d>{N}|n/a) · (?P<t>{N}) s$",
     "M2: {s}: η on Km set aside · {m_txt} · ΔBIC {d} · {t} s", None),
    ("m2_len_pen", rf"^\[M2\] longueur de chaîne : pénalité de (?P<p>{N}) par transfert \(log\(nobs\), nobs=(?P<n>\d+)\) — BIC comparé = BIC_n \+ n×pénalité$",
     "M2: transit chain length: penalty of {p} per transfer (log(nobs), nobs={n}) — compared BIC = BIC_n + n×penalty", None),
    ("m2_len_fit", rf"^\[M2\] longueur (?P<l>n\d+) · départ (?P<d>{S}) : OFV (?P<o>{N}) · BIC (?P<b>{N}) · converged=(?P<c>\w+) · (?P<t>{N}) s$",
     "M2: chain length {l} · start {d}: OFV {o} · BIC {b} · converged={c} · {t} s", None),
    ("m2_len_keep", rf"^\[M2\] longueur (?P<l>n\d+) : départ RETENU « (?P<d>[^»]+) » · l'autre départ perd (?P<p>{N}) points d'OFV$",
     "M2: chain length {l}: start '{d}' RETAINED · the other start is worse by {p} OFV points", None),
    ("m2_len_arb", rf"^\[M2\] longueur avant arbitrage : (?P<a>{S}) (?P<l>n\d+) → (?P<b>{S}) · BIC brut (?P<r>{N}) \+ pénalité (?P<p>{N}) = (?P<t>{N})$",
     "M2: chain length before arbitration: {a} {l} → {b} · raw BIC {r} + penalty {p} = {t}", None),
    ("m2_struct", rf"^\[M2\] structure = (?P<s>{S}) · base = (?P<b>{S}) · estimabilité = (?P<e>{S})(?: · parallèle = (?P<p>{S}))?$",
     "M2: STRUCTURE CHOSEN: {s} · basis: {b} · estimability: {e}{p_txt}", None),
    ("m2_imposed", r"^\[M2\] structure IMPOSÉE : (?P<s>\S+) — un seul candidat, aucune recherche$",
     "M2: structure IMPOSED: {s} — a single candidate, no search", None),
    ("m3_ref", rf"^\[M3/\(c1\)\] référence du ΔBIC : (?P<r>{S}) · BIC = (?P<b>{N}) \(optimisation séparée : (?P<o>{N}) · écart (?P<d>{N})\)$",
     "M3: ΔBIC reference: {r} · BIC = {b} (separate optimisation: {o} · difference {d})", None),
    ("m3_blind", r"^\[M3/priors\] aucun prior biologique \((?P<o>[^)]*)\) — criblage aveugle, ce qui est un mode VALIDE du pilier, pas un défaut \(invariant §[0-9.]+\)$",
     "M3: no biological prior ({o}) — blind screening, which is a VALID mode of the engine, not a defect",
     "GOOD AM note: GOOD AM ships no literature priors, so this is always the case here."),
    ("m3_dict", r"^\[M3/priors\] dictionnaire : (?P<o>\S+) → (?P<n>\d+) colonne\(s\) de sens déclaré ; appariement PAR LE PONT `pillar_a_covariate`, jamais par le nom de la colonne$",
     "M3: covariate dictionary: {o} → {n} column(s) with a declared meaning; matching is done THROUGH the `pillar_a_covariate` bridge, never by the column name",
     "GOOD AM note: the engine uses this dictionary only to match literature priors, which GOOD AM does not ship. "
     "Your column descriptions are kept in column_mapping.json in the run folder."),
    ("m3_nopr", r"^\[M3/priors\]\s+(?P<c>\S+) : aucun prior \((?P<m>[^)]*)\)$",
     "M3: {c}: no prior ({m})", None),
    ("m3_p_start", r"^\[M3/proposition\] départ : (?P<n>\d+) effet\(s\) REPRIS(?P<rest>.*)$",
     "M3 (proposition): start with {n} effect(s) carried over{rest}", None),
    ("m3_p_iter", r"^\[M3/proposition\] itération (?P<i>\d+) : (?P<n>\d+) paire\(s\) proposée\(s\) sans SAEM — ?(?P<l>.*)$",
     "M3 (proposition): iteration {i}: {n} covariate→parameter pair(s) proposed without SAEM{l_txt}", None),
    ("m3_p_drop_forced", rf"^\[M3/proposition\] itération (?P<i>\d+) : RETIRE (?P<pr>\S+) · coût (?P<k>{N}) \(forcé\)$",
     "M3 (proposition): iteration {i}: REMOVED {pr} · cost {k} (forced)", None),
    ("m3_p_drop", rf"^\[M3/proposition\] itération (?P<i>\d+) : RETIRE (?P<pr>\S+) · coût (?P<k>{N})$",
     "M3 (proposition): iteration {i}: REMOVED {pr} · cost {k}", None),
    ("m3_line8", r"^\[M3\] ⛔ LIGNE 8 : " + _M3_LINE8, "M3: ⛔ LINE 8: " + _M3_LINE8_EN, None),
    ("m6_line8", r"^\[M6\] ⛔ LIGNE 8 : " + _M6_LINE8, "M6: ⛔ LINE 8: " + _M6_LINE8_EN, None),
    ("m3_p_stop", r"^\[M3/proposition\] arrêt : (?P<m>\S+) · (?P<n>\d+) terme\(s\) retenu\(s\) en (?P<i>\d+) itération\(s\) et (?P<a>\d+) ajustement\(s\)$",
     "M3 (proposition): stop ({m}) · {n} term(s) retained after {i} iteration(s) and {a} fit(s)", None),
    ("m3", rf"^\[M3\] covariables retenues = (?P<n>\d+) · BIC = (?P<b>{N})$",
     "M3: COVARIATES RETAINED: {n} · BIC = {b}", None),
    ("m6", rf"^\[M6\] formes covariables retenues = (?P<n>\d+) · BIC = (?P<b>{N})$",
     "M6: covariate shapes retained: {n} · BIC = {b}", None),
    ("m5_none", r"^\[M5\] ⚠️ AUCUN MODÈLE D'ERREUR RÉSIDUELLE ADMISSIBLE — le modèle publié est retenu PAR DÉFAUT, ce n'est pas un choix entre candidats valides\. Motifs par modèle :$",
     "M5: ⚠️ NO residual error model is ADMISSIBLE — the model is kept BY DEFAULT, not chosen among valid candidates. Reasons per model:", None),
    ("m5_none_l17", r"^\[M5\] ⚠️ AUCUN MODÈLE D'ERREUR RÉSIDUELLE ADMISSIBLE, mais la garde L17 a TRANCHÉ \((?P<why>.*)\) — le retenu n'est donc PAS un défaut\. Motifs par modèle :$",
     "M5: ⚠️ NO residual error model is ADMISSIBLE, but guard L17 DECIDED ({why}) — the kept model is therefore NOT a default. Reasons per model:", None),
    ("m5_reason", r"^\[M5\]\s{2,}(?P<e>\S+) : (?P<why>.+)$", "M5:   {e}: {why}", None),
    ("m7_precision", rf"^\[M7/précision\] RETIRE (?P<pr>\S+) \(RSE (?P<k>{N}) %\) · BIC (?P<b1>{N}) → (?P<b2>{N})$",
     "M7 (precision): REMOVED {pr} (RSE {k} %) · BIC {b1} → {b2}", None),
    ("m4", r"^\[M4\] IOV = (?P<v>\w+) · (?:(?P<k>\d+) κ · )?IIV active = (?P<n>\d+)(?P<rest>.*)$",
     "M4: inter-occasion variability (IOV) = {v} · parameters with between-subject variability (IIV): {n}{rest}", None),
    ("m5", rf"^\[M5\] erreur résiduelle = (?P<e>{S}) · BIC = (?P<b>{N})$",
     "M5: RESIDUAL ERROR: {e} · BIC = {b}", None),
    ("m7_stale", r"^\[M7\] décisions périmées à rejouer : (?P<l>.*)$",
     "M7: outdated decisions to replay: {l}", None),
    ("m7_start", r"^\[M7\] re-contrôle structural avec le modèle final, puis rejeu des décisions périmées$",
     "M7: structural re-check with the final model, then replay of the outdated decisions", None),
    ("m7", rf"^\[M7\] structure = (?P<s>{S}) · base = (?P<b>{S}) · statut = (?P<t>.*)$",
     "M7: structure = {s} · basis: {b} · status: {t_txt}", None),
    ("m8", r"^\[M8\] diagnostic flux = (?P<s>\S+)(?P<nl> · nonlinéaire)?$",
     "M8: residual flux diagnostic = {s}{nl_txt}", None),
    ("m9", r"^\[M9\] vérification = (?P<s>\S+) · (?P<f>\d+) échec\(s\), (?P<w>\d+) avertissement\(s\)$",
     "M9: verification = {s} · {f} failure(s), {w} warning(s)", None),
    ("m10", r"^\[M10\] manifeste B→C = (?P<p>\S+) · composé = (?P<c>.*) \((?P<cs>[^)]*)\) · estimabilité par paramètre = (?P<e>.*)$",
     "M10: model manifest written: {p} · compound: {c_txt} ({cs}) · estimability by parameter: {e}",
     "GOOD AM note: without a drug name on screen 2, the engine names the compound after the file name."),
]
_LINES = [(i, re.compile(rx), en, note) for i, rx, en, note in _LINES]

_KM_B_NOTE = ("GOOD AM note: rule (b) of M2: if one probe of η on Km in the arbitration was cut by the clock, η on Km is "
              "applied to no candidate of that arbitration, so that all candidates are compared after the same "
              "exploration.")

_WARNINGS = [
    ("w_m2_loop", r"^M2 : BOUCLE SÉQUENTIELLE — (?P<a>\d+) structure\(s\) ajustée\(s\) sur (?P<b>\d+) disponibles ; (?P<c>\d+) n'ont PAS été essayées \((?P<l>[^)]*)\)\. La structure retenue est la meilleure du CHEMIN parcouru, pas le meilleur des \d+",
     "M2: SEQUENTIAL LOOP — {a} structure(s) fitted out of {b} available; {c} were NOT tried ({l}). The retained "
     "structure is the best of the PATH explored, not the best of all {b}.",
     "GOOD AM note: the engine's sentence goes on to quote a proposer top-3 accuracy of 0.36. That figure belongs to an "
     "earlier proposer; for the shipped one, see README, 'Model files' (48 % on held-out simulated data)."),
    ("w_m2_notev", r"^M2 : (?P<n>\d+) candidat\(s\) NON ÉVALUÉ\(S\) DANS LE BUDGET par candidat \((?P<l>.*?)\)\. Ils sont EXCLUS de l'arbitrage du BIC",
     "M2: {n} candidate(s) NOT EVALUATED within the per-candidate budget ({l}). They are EXCLUDED from the BIC "
     "arbitration: the BIC of a truncated optimisation is not comparable to that of a converged one. The retained "
     "structure is therefore the best of the candidates EVALUATED, not of those tried. The engine adds that a time "
     "limit is not neutral towards structures: a family that is intrinsically costlier (Michaelis-Menten on the "
     "measured datasets) is excluded by any limit below its cost.", None),
    ("w_m7_unread", r"^M7 : le réajustement de (?P<s>\S+) est NON LISIBLE \(budget\) — exclu, et ce n'est pas un échec\.$",
     "M7: the refit of {s} is NOT READABLE (budget) — excluded, and this is not a failure.", None),
    ("w_m9_boot", r"^M9 : stabilité bootstrap NON mesurée \((?P<r>[^)]*)\)",
     "M9: bootstrap stability NOT measured ({r_txt}). `bootstrap_stability` will be empty. This is NOT a verdict of "
     "zero stability.",
     "GOOD AM note: the engine's sentence also mentions 'Pillar C', a later stage of the thesis that GOOD AM does not include."),
    ("w_m2_km_b_unkept", r"^M2/η_Km : règle \(b\) NON appliquée à (?P<s>\S+) — l'ajustement d'avant la sonde n'a pas été gardé, et le refaire coûterait un ajustement que cette règle ne doit pas payer\.",
     "M2 (η on Km): rule (b) NOT applied to {s} — the fit from before the probe was not kept, and redoing it would cost "
     "a fit that this rule must not pay for.",
     _KM_B_NOTE),
    ("w_m2_km_b_half", r"^M2/η_Km : règle \(b\) NON appliquée à (?P<s>\S+) — présent dans (?P<w>la table seule|l'arbitrage seul)\. Retirer η_Km d'un seul des deux ferait dire deux choses à l'étage\.",
     "M2 (η on Km): rule (b) NOT applied to {s} — present in {w_txt}. Removing η on Km from only one of the two would make "
     "the stage say two different things.",
     _KM_B_NOTE),
    ("w_m2_km_b_applied", r"^M2/η_Km : règle \(b\) APPLIQUÉE — sonde\(s\) coupée\(s\) : (?P<k>.*?) — η_Km retiré de (?P<r>.*?) pour que l'arbitrage compare des candidats explorés de la même façon\. Mesuré sur apod_drug_08 \(03/11\) : une sonde coupée sur deux avait fait basculer la structure retenue de 2cmt_iv_mm à 1cmt_iv_mm\.",
     "M2 (η on Km): rule (b) APPLIED — probe(s) cut: {k} — η on Km removed from {r} so that the arbitration compares "
     "candidates explored in the same way. Measured on apod_drug_08 (03/11): one cut probe out of two had switched "
     "the retained structure from 2cmt_iv_mm to 1cmt_iv_mm. CONSEQUENCE TO READ: this arm loses the η on Km probe "
     "on ALL its candidates — it is the per-candidate budget that must avoid this, not this rule.",
     _KM_B_NOTE),
    ("w_m8_nl_sat", r"^M8 : signal non lineaire detecte et la structure retenue EST saturable \((?P<st>[^)]*)\) : residu restant, pas axe manquant$",
     "M8: nonlinear signal detected and the retained structure IS saturable ({st}): a remaining residual, not a missing axis", None),
    ("w_m8_nl_tested", rf"^M8 : signal non lineaire detecte; l'homologue saturable A ETE TESTE par le re-controle M7 a jeu d'effets egal et REJETE \(gain (?P<g>{N}) BIC, seuil 10\)$",
     "M8: nonlinear signal detected; the saturable counterpart WAS TESTED by the M7 re-check with the same effects and REJECTED (gain {g} BIC, threshold 10)", None),
    ("w_m8_nl_unread", r"^M8 : signal non lineaire detecte; l'homologue saturable a ete teste par M7 \(gain non lisible dans la trace\)$",
     "M8: nonlinear signal detected; the saturable counterpart was tested by M7 (gain not readable in the trace)", None),
    ("w_m8_nl_not", r"^M8 : signal non lineaire detecte; l'axe saturable N'A PAS ete examine \((?P<e>[^)]*)\) — M7 doit tourner pour que l'homologue MM entre dans les candidats$",
     "M8: nonlinear signal detected; the saturable axis was NOT examined ({e}) — M7 must run for the MM counterpart to enter the candidates", None),
    ("w_m5_none", r"^M5 : AUCUN des (?P<n>\d+) modèles d'erreur résiduelle n'est admissible — « (?P<e>[^»]+) » est retenu PAR DÉFAUT\. (?P<why>.*)$",
     "M5: NONE of the {n} residual error model(s) is admissible — “{e}” is kept BY DEFAULT. Reasons: {why}", None),
    ("w_m7_precision", rf"^M7/précision : effet\(s\) retiré\(s\) du modèle final, au-dessus du plafond de (?P<thr>{N}) % : (?P<lst>.*)$",
     "M7 (precision): effect(s) removed from the final model, above the {thr} % ceiling: {lst}", None),
    ("w_rse_struct", rf"^RSE de paramètre structurel au-dessus de (?P<thr>{N}) % : (?P<lst>.*)$",
     "Structural parameter RSE above {thr} %: {lst}", None),
    ("w_m3_line8", r"^M3/ligne 8 : " + _M3_LINE8, "M3 (line 8): " + _M3_LINE8_EN, None),
    ("w_m6_line8", r"^M6/ligne 8 : " + _M6_LINE8, "M6 (line 8): " + _M6_LINE8_EN, None),
]
_WARNINGS = [(i, re.compile(rx, re.S), en, note) for i, rx, en, note in _WARNINGS]

_BRIDGE_NOTES = [
    ("b_policy_absent", r"^aucune politique en (?P<p>\S+) — la boucle doit se replier sur le BIC$",
     "no policy at {p} — the loop must fall back on the BIC", None),
    ("b_load_failed", r"^chargement (?:du )?modèle échoué ?: ?(?P<e>.*)$", "model loading failed: {e}", None),
    ("b_elim_absent", r"^classeur absent: (?P<p>\S+)$", "classifier absent: {p}", None),
]
_BRIDGE_NOTES = [(i, re.compile(rx), en, note) for i, rx, en, note in _BRIDGE_NOTES]

_WORDS = {"convergé": "converged", "non convergé": "not converged", "inadmissible": "not admissible",
          "ADMISSIBLE": "admissible", "declaree": "declared", "inferee": "inferred", "absent": "absent",
          "jeu": "dataset", "aveugle": "blind", "dictionnaire_absent": "dictionary absent"}


_KM_MOTIFS = {"ajustement avec η_Km échoué": "the fit with η on Km failed",
              "non convergé — c'est le cas ATTENDU (7/16 mesuré)": "not converged — this is the EXPECTED case (7/16 measured)",
              "convergé mais n'améliore pas le BIC": "converged but does not improve the BIC"}


def _fill(template: str, g: dict) -> str:
    g = {k: ("" if v is None else v) for k, v in g.items()}
    for k in ("c", "a", "o", "m"):
        if k in g and g[k] in _WORDS:
            g[k] = _WORDS[g[k]]
    if "x" in g and g["x"]:
        m = re.search(r"(\d+)/(\d+)", g["x"])
        g["x"] = f" (extension {m.group(1)} of {m.group(2)})" if m else g["x"]
    g["p_txt"] = f" · parallel model: {g['p']}" if g.get("p") and "{p_txt}" in template else ""
    if "{l_txt}" in template:
        g["l_txt"] = f": {g['l']}" if g.get("l", "").strip() else ""
    if "{t_txt}" in template:
        t = g.get("t", "")
        g["t_txt"] = "clean" if t == "clean" else t.replace("encore périmées : ", "still outdated: ")
    if "{m_txt}" in template:
        g["m_txt"] = _KM_MOTIFS.get(g.get("m", ""), g.get("m", ""))
    if "{w_txt}" in template:
        g["w_txt"] = {"la table seule": "the table only", "l'arbitrage seul": "the arbitration only"}.get(g.get("w"), g.get("w"))
    if "{nl_txt}" in template:
        g["nl_txt"] = " · nonlinear" if g.get("nl") else ""
    if "{c_txt}" in template:
        g["c_txt"] = "guessed from the file name" if g.get("c") == "deviné sur le radical" else g.get("c", "")
    if "{r_txt}" in template:
        g["r_txt"] = g.get("r", "").replace("données ou options absentes à l'appel",
                                            "data or options absent at the call")
    if "rest" in g:
        g["rest"] = g["rest"].strip()
        g["rest"] = (" · " + g["rest"].lstrip("· ")) if g["rest"] else ""
    return template.format(**g)


def _translate(text: str, table) -> dict:
    t = text.strip()
    for mid, rx, en, note in table:
        m = rx.search(t)
        if m:
            try:
                return {"original": text, "english": _fill(en, m.groupdict()), "known": True, "id": mid, "note": note}
            except (KeyError, IndexError, ValueError):
                break
    return {"original": text, "english": text, "known": False, "id": None, "note": None}


def translate_line(line: str) -> dict:
    """One engine stage line ("[M2] ...")."""
    return _translate(line, _LINES)


def translate_warning(text: str) -> dict:
    """One entry of model_state.json "warnings"."""
    return _translate(text, _WARNINGS)


def translate_bridge_note(text: str) -> dict:
    return _translate(text, _BRIDGE_NOTES)
