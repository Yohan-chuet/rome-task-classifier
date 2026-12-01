"""
Réparation des tâches bruitées par l'extraction (sans LLM), reprise de reformatage_tache/main.py.

Certaines tâches coupent un mot en deux ("sti" au lieu de "gestion", "uvelable" au lieu de
"renouvelable"). Comme chaque tâche est un morceau de sa `description`, on retrouve le mot
entier en recollant les lettres voisines, puis on vérifie au dictionnaire.

Utilisation :  repair_tasks(df, column="task")
"""
import re
import unicodedata
from functools import lru_cache
from typing import NamedTuple, Optional

import pandas as pd
from spellchecker import SpellChecker
from wordfreq import zipf_frequency

# Un mot de moins de MIN_RARE_WORD_LENGTH lettres doit être dans le dictionnaire
# strict (wordfreq est trop permissif sur "sti", "res", "che"...).
MIN_RARE_WORD_LENGTH = 6
MIN_RARE_WORD_ZIPF = 1.5     # fréquence wordfreq minimale d'un mot long absent du dico
MAX_UNKNOWN_RATIO = 0.34     # part max de mots inconnus tolérée (jargon, noms propres...)
MAX_GLUE_LENGTH = 30         # au-delà, le voisin collé n'est pas un mot : on n'y touche pas
EDGE_PUNCTUATION = " \t\n,;:.-–—•*'’\"/|"
MAX_STRAY_LETTERS = 2        # "oPréparer" : au plus 2 lettres de l'ancien segment collées au début

STOP_WORDS = {
    # français
    "le", "la", "les", "l", "un", "une", "des", "de", "du", "d", "et", "ou", "en", "au",
    "aux", "à", "a", "y", "ce", "ces", "cet", "cette", "son", "sa", "ses", "leur", "leurs",
    "ne", "pas", "que", "qui", "quoi", "dont", "où", "par", "pour", "sur", "sous", "dans",
    "avec", "sans", "se", "s", "si", "ni", "nos", "notre", "vos", "votre", "vous", "nous",
    "il", "elle", "ils", "elles", "on", "je", "tu", "me", "te", "t", "m", "c", "n", "j",
    "qu", "est", "sont", "être", "etc", "plus", "très", "tout", "tous", "comme", "afin",
    "ainsi", "aussi", "mais", "donc", "car", "lors",
    # anglais
    "the", "an", "and", "or", "of", "to", "in", "on", "at", "for", "with", "by", "from",
    "as", "is", "are", "be", "this", "that", "it", "its", "their", "our", "your", "we",
    "you", "they",
}

# "l'", "d'", "qu'"... : l'élision n'est pas un mot, on l'enlève avant de vérifier.
ELISION = re.compile(r"\b(?:[cdjlmnst]|qu|jusqu|lorsqu|puisqu)['’]", re.IGNORECASE)


@lru_cache(maxsize=None)
def load_dictionaries():
    """Dictionnaires français et anglais (les offres sont bilingues)."""
    return SpellChecker(language="fr"), SpellChecker(language="en")


@lru_cache(maxsize=None)
def is_word(word: str) -> bool:
    """Vrai si `word` est un mot du dictionnaire français ou anglais."""
    word = unicodedata.normalize("NFC", word.lower())
    if len(word) == 1:
        return word in {"a", "à", "y"}
    if any(word in dictionary for dictionary in load_dictionaries()):
        return True
    frequency = max(zipf_frequency(word, "fr"), zipf_frequency(word, "en"))
    return len(word) >= MIN_RARE_WORD_LENGTH and frequency >= MIN_RARE_WORD_ZIPF


def is_known_word(word: str) -> bool:
    """Mot du dictionnaire, mais aussi sigle (BIM, CVC) ou mot avec chiffre (3D)."""
    is_acronym = len(word) > 1 and word.isupper()
    return is_word(word) or is_acronym or any(c.isdigit() for c in word)


def split_words(text: str) -> list:
    return re.findall(r"\w+", ELISION.sub(" ", text))


def is_segment_boundary(text: str, k: int) -> bool:
    """
    Vrai si deux segments de texte ont été recollés entre text[k-1] et text[k].
    "sécurité|Une" (minuscule puis Majuscule) ou "DÉFI|Gestion" (MAJUSCULES puis
    Mot capitalisé). Ce n'est alors pas un mot coupé : on ne le traverse pas.
    """
    if not 0 < k < len(text):
        return False
    before, after = text[k - 1], text[k]
    if before.islower() and after.isupper():
        return True
    next_is_lower = k + 1 < len(text) and text[k + 1].islower()
    return before.isupper() and after.isupper() and next_is_lower


def first_boundary(word: str):
    """Index de la première frontière de segment dans `word` (None s'il n'y en a pas)."""
    return next((k for k in range(1, len(word)) if is_segment_boundary(word, k)), None)


def last_boundary(word: str):
    return next((k for k in range(len(word) - 1, 0, -1) if is_segment_boundary(word, k)), None)


def letters_glued_left(description: str, start: int) -> str:
    """Lettres collées juste avant la tâche (sans espace) : le début du mot coupé."""
    i = start
    while i > 0 and description[i - 1].isalnum() and not is_segment_boundary(description, i):
        i -= 1
    return description[i:start]


def letters_glued_right(description: str, end: int) -> str:
    """Lettres collées juste après la tâche (sans espace) : la fin du mot coupé."""
    j = end
    while j < len(description) and description[j].isalnum() and not is_segment_boundary(description, j):
        j += 1
    return description[end:j]


def locate(task: str, description: str, cursor: int) -> int:
    """
    Position de la tâche dans la description, ou -1 si introuvable.
    Les extractions d'une même offre sont dans l'ordre du texte : on cherche
    d'abord après la tâche précédente (évite de tomber sur un autre "sti"),
    puis depuis le début en secours.
    """
    position = description.find(task, cursor)
    return position if position >= 0 else description.find(task)


def glue_cut_word(task: str, description: str, position: int):
    """
    Recolle les mots coupés aux deux bords de la tâche.
    Exemple : "sti" dans "ge|sti|on" -> "gestion".
    Cas particulier : si le bord contient une majuscule collée ("sL'inspection",
    "conformesS"), ce n'est pas un mot coupé mais le reste d'un segment voisin :
    on le jette au lieu de le recoller.

    Renvoie (tâche réparée, True si un bord a été traité).
    """
    end = position + len(task)
    left = letters_glued_left(description, position) if task[0].isalnum() else ""
    right = letters_glued_right(description, end) if task[-1].isalnum() else ""
    if len(left) > MAX_GLUE_LENGTH:
        left = ""
    if len(right) > MAX_GLUE_LENGTH:
        right = ""

    if left:
        first, _, rest = task.partition(" ")
        k = first_boundary(first)
        task = (first[k:] + " " + rest).strip() if k else left + task
    if right:
        beginning, _, last = task.rpartition(" ")
        k = last_boundary(last)
        task = (beginning + " " + last[:k]).strip() if k else task + right
    return task, bool(left or right)


def remove_stray_letters(task: str) -> str:
    """
    Enlève les lettres isolées que l'extraction a collées aux bords de la tâche :
      "oPréparer les plans" -> "Préparer les plans"   (fin du segment précédent)
      "assurance qualitéS"  -> "assurance qualité"    (début du segment suivant)
      "dans la région de l" -> "dans la région de"    (élision orpheline)
    On ne coupe que si le reste est un vrai mot, pour épargner "kW", "pH"...
    """
    first, _, rest = task.partition(" ")
    k = first_boundary(first)
    words_after = split_words(first[k:]) if k else []
    if k and k <= MAX_STRAY_LETTERS and words_after and is_word(words_after[0]):
        task = (first[k:] + " " + rest).strip()

    beginning, _, last = task.rpartition(" ")
    k = last_boundary(last)
    if k and k == len(last) - 1 and len(last[:k]) >= 3 and is_word(last[:k]):
        task = (beginning + " " + last[:k]).strip()

    return re.sub(r"\s+(?:[cdjlmnst]|qu|jusqu|lorsqu|puisqu)$", "", task, flags=re.IGNORECASE)


def clean_edges(task: str) -> str:
    """Retire ponctuation et lettres parasites aux bords, normalise les espaces."""
    task = task.strip(EDGE_PUNCTUATION)
    return " ".join(remove_stray_letters(task).strip(EDGE_PUNCTUATION).split())


class RepairedTask(NamedTuple):
    text: str
    was_repaired: bool
    span: Optional[tuple]       # (début, fin) du texte réparé dans la description, None si introuvable


def repair_task(task: str, description: str, position: int) -> RepairedTask:
    """
    Réparation d'UNE tâche : recoller le mot coupé, retirer les lettres parasites,
    nettoyer la ponctuation des bords. `position` est le début de la tâche dans la
    description (-1 si inconnue). On renvoie aussi la position du résultat (utile
    pour fusionner les voisins).
    """
    was_repaired = False
    if position >= 0:
        task, was_repaired = glue_cut_word(task, description, position)

    text = clean_edges(task)
    was_repaired = was_repaired or text != " ".join(task.strip(EDGE_PUNCTUATION).split())

    span = None
    if position >= 0:
        start = description.find(text, max(0, position - MAX_GLUE_LENGTH))
        if 0 <= start <= position + MAX_GLUE_LENGTH:
            span = (start, start + len(text))
    return RepairedTask(text, was_repaired, span)


def task_status(text: str, was_repaired: bool) -> str:
    """
    - ok              : tous les mots sont connus, rien à faire
    - repare          : un mot coupé a été recollé, le résultat est propre
    - repare_mot_seul : idem mais il ne reste qu'UN mot ("er" -> "contrôler") : le
                        mot est juste, mais ce n'est probablement pas une vraie tâche
    - fusionne        : (attribué après coup par merge_fragments)
    - a_verifier      : trop de mots inconnus (jargon, faute, mots collés...)
    - irrecuperable   : aucun mot utile reconnu ("de", "s", "uvelable"...)
    """
    words = split_words(text)
    useful_words = [w for w in words if w.lower() not in STOP_WORDS]
    if not any(is_known_word(w) for w in useful_words):
        return "irrecuperable"
    unknown = sum(1 for w in words if not is_known_word(w))
    if unknown / len(words) > MAX_UNKNOWN_RATIO:
        return "a_verifier"
    if not was_repaired:
        return "ok"
    return "repare" if len(words) > 1 else "repare_mot_seul"


# Seuls les mots recollés après une coupure sont fusionnés. Un mot vide isolé
# ("et", "le") n'est pas un morceau de phrase fiable, même avec sa position.
FRAGMENT_STATUSES = {"repare_mot_seul"}
VALID_NEIGHBOR_STATUSES = {"ok", "repare", "a_verifier"}    # tâches qui peuvent absorber un fragment


def group_by_description(descriptions: list):
    """Indices des lignes qui partagent la même description (une offre = un groupe)."""
    groups = {}
    for i, description in enumerate(descriptions):
        groups.setdefault(description, []).append(i)
    return groups.values()


def are_touching(description: str, left_end: int, right_start: int) -> bool:
    """
    Deux morceaux se touchent s'il n'y a que des espaces entre eux dans la description.
    Il faut au moins un espace : sans espace ("règlementairesCollabore"), ce sont
    deux segments recollés par la source, pas une même phrase.
    """
    gap = description[left_end:right_start]
    return left_end < right_start and not gap.strip()


def find_neighbor(i: int, indices: list, description: str, tasks: list, statuses: list, spans: list):
    """
    Tâche valide qui contient le fragment i, ou qui le touche (à droite d'abord,
    puis à gauche). None si le fragment est isolé.
    Une majuscule marque le début d'une autre phrase : "pourvoir" + "Inspection
    et entretien..." ne sont PAS une même phrase, "étroite" + "collaboration" si.
    """
    start, end = spans[i]
    container = right = left = None
    for k in indices:
        if k == i or spans[k] is None or statuses[k] not in VALID_NEIGHBOR_STATUSES:
            continue
        start_k, end_k = spans[k]
        if start_k <= start and end <= end_k:
            container = k
        elif are_touching(description, end, start_k) and not tasks[k][:1].isupper():
            right = k
        elif are_touching(description, end_k, start) and not tasks[i][:1].isupper():
            left = k
    for neighbor in (container, right, left):
        if neighbor is not None:
            return neighbor
    return None


def merge_fragments(descriptions: list, tasks: list, statuses: list, spans: list) -> None:
    """
    Remet un fragment dans sa phrase. Modifie `tasks` et `statuses` sur place.

    Exemple : l'extraction a produit deux lignes pour une même phrase,
        "te"                                   -> "étroite"   (fragment réparé)
        "collaboration avec des équipes..."    (la suite, juste derrière)
    On reprend le texte de la description de la première à la dernière lettre :
        "étroite collaboration avec des équipes..."
    La tâche voisine reçoit ce texte complet ; le fragment prend le même texte et
    le statut "fusionne" (il reste une ligne, rien n'est supprimé).
    """
    absorbed_by = {}
    for indices in group_by_description(descriptions):
        description = descriptions[indices[0]]
        for i in indices:
            if statuses[i] not in FRAGMENT_STATUSES or spans[i] is None:
                continue
            k = find_neighbor(i, indices, description, tasks, statuses, spans)
            if k is None:
                continue
            start = min(spans[i][0], spans[k][0])
            end = max(spans[i][1], spans[k][1])
            spans[k] = (start, end)
            tasks[k] = clean_edges(description[start:end])
            statuses[k] = task_status(tasks[k], True)
            absorbed_by[i] = k

    for i, k in absorbed_by.items():
        tasks[i], statuses[i], spans[i] = tasks[k], "fusionne", spans[k]


def task_position(raw: str, description: str, start, end, cursor: int) -> int:
    """
    Position de la tâche (sans les espaces autour) dans la description.
    On utilise char_start/char_end quand ils redonnent bien la tâche ; sinon
    (fichier sans positions) on retombe sur la recherche du texte (locate).
    """
    if pd.notna(start) and pd.notna(end) and description[int(start):int(end)] == raw:
        return int(start) + len(raw) - len(raw.lstrip())
    return locate(raw.strip(), description, cursor)


def repair_tasks(df, column="task", description_column="description"):
    """
    Répare les tâches bruitées SANS supprimer aucune ligne.

    1) repair_task     : recolle les mots coupés, retire les lettres parasites
    2) task_status     : juge le résultat avec le dictionnaire
    3) merge_fragments : remet les fragments dans leur phrase

    Colonnes :
      - <column>               : la tâche réparée (remplace l'ancienne)
      - <column>_raw           : la tâche d'origine, avec ses positions char_start/char_end
      - clean_start/clean_end  : la position de la tâche réparée dans la description
      - status                 : ok / repare / repare_mot_seul / fusionne / a_verifier / irrecuperable
    """
    starts = df["char_start"] if "char_start" in df.columns else [None] * len(df)
    ends = df["char_end"] if "char_end" in df.columns else [None] * len(df)

    descriptions, repaired_tasks, statuses, spans = [], [], [], []
    previous_description, cursor = None, 0

    for raw, description, start, end in zip(df[column], df[description_column], starts, ends):
        raw = raw if isinstance(raw, str) else ""
        description = description if isinstance(description, str) else ""
        if description != previous_description:
            previous_description, cursor = description, 0

        task = raw.strip()
        result = RepairedTask(task, False, None)
        if task:
            position = task_position(raw, description, start, end, cursor)
            cursor = max(cursor, position + 1)
            result = repair_task(task, description, position)

        descriptions.append(description)
        repaired_tasks.append(result.text)
        statuses.append(task_status(result.text, result.was_repaired))
        spans.append(result.span)

    merge_fragments(descriptions, repaired_tasks, statuses, spans)

    df = df.copy()
    df.insert(df.columns.get_loc(column) + 1, f"{column}_raw", df[column])
    df[column] = repaired_tasks
    df["clean_start"] = pd.array([sp[0] if sp else None for sp in spans], dtype="Int64")
    df["clean_end"] = pd.array([sp[1] if sp else None for sp in spans], dtype="Int64")
    df["status"] = statuses

    print(f"Taches traitees : {len(df)}")
    for status, n in df["status"].value_counts().items():
        print(f"   {status:15} {n:7d}  ({n / len(df) * 100:.1f}%)")
    return df
