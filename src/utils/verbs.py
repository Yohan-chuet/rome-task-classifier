"""
Détection des tâches qui commencent par un verbe d'action (français ou anglais).

Principe
--------
Les listes ACTION_VERBS_* contiennent les verbes à l'infinitif / forme de base.
On en déduit toutes leurs formes conjuguées (formes_verbales), puis on retire
les formes qui sont AUSSI des noms d'activité ("suivi", "entretien", "training"...) :
sinon "Suivi de chantier" ou "Training programs" passeraient pour des verbes.
La forme de base d'un verbe de la liste reste toujours un verbe ("Work with...").
Les accents sont ignorés (les listes sont écrites sans accents).

Utilisation :  starts_with_verb("S'assurer du respect des normes")  -> True
(repris de reformatage_tache/verbes.py)
"""

import re
import unicodedata
from functools import lru_cache



ACTION_VERBS_FR: frozenset[str] = frozenset(
    """
    accompagner accomplir accueillir acheminer acheter actualiser adapter administrer
    agencer aider ajuster alimenter amenager ameliorer analyser animer appliquer apporter
    apprendre approuver approvisionner archiver assainir assembler assister assurer
    attribuer augmenter automatiser avertir batir batir calculer calibrer categoriser
    cerner certifier changer charger chercher choisir circuler citer clarifier classer
    classifier collaborer collecter combler commander commenter communiquer comparer
    compiler completer composer comprendre concevoir concilier conclure conduire confectionner
    configurer confirmer conseiller conserver consigner consolider constituer construire
    consulter contacter contribuer controler convertir coordonner corriger creer cueillir
    cultiver decharger decider declarer decrire deleguer demander demarrer demonter
    denombrer dependre deplacer deployer depouiller determiner developper diagnostiquer
    diffuser diriger discuter distribuer documenter donner dresser echanger ecouter ecrire
    editer effectuer elaborer emballer embaucher encadrer enregistrer enseigner entretenir
    entreposer envoyer epauler equilibrer equiper etablir etiqueter etudier evaluer eviter
    examiner executer expedier expliquer exploiter exporter fabriquer faciliter faconner
    faire favoriser fiabiliser fidéliser filtrer finaliser fixer former formuler fournir
    garantir garder generer gerer guider habiliter identifier illustrer implanter implementer
    importer informer initier inscrire inspecter installer instruire integrer interagir
    interpreter intervenir interviewer introduire inventorier investiguer joindre justifier
    lancer laver lier limiter lire livrer localiser maintenir manipuler manoeuvrer manutentionner
    mesurer mettre mobiliser modeliser moderer modifier monter motiver negocier nettoyer
    normaliser noter observer obtenir offrir operer optimiser orchestrer organiser orienter
    ouvrir pallier participer partager peindre percevoir perfectionner permettre planifier
    porter poser preparer prescrire presenter preserver prevenir prevoir prioriser proceder
    produire programmer promouvoir proposer proteger prouver publier questionner ramasser
    ranger realiser recevoir rechercher recommander recruter rediger reduire referencer
    regler regrouper rehausser relancer relever remettre remplacer remplir rencontrer
    rendre renforcer renouveler renseigner reparer repartir reperer repondre reporter
    representer resoudre respecter responsabiliser rassembler retirer reunir reussir
    revoir saisir sauvegarder securiser selectionner sensibiliser servir simplifier soigner
    solliciter souder soulever soumettre soutenir standardiser stimuler stocker structurer
    suggerer superviser suivre supporter surveiller synthetiser tenir tester traduire
    traiter transferer transformer transmettre transporter travailler trier utiliser
    valider valoriser veiller vendre verifier
    definir agir connaitre demontrer echantillonner remplir maitriser accueillir
    approfondir batir concevoir accroitre acquerir soutenir surveiller entretenir
    nettoyer peindre souder ranger deballer emballer livrer conduire animer
    abattre aboutir accelerer accentuer acheminer actionner adjoindre affecter
    afficher affuter agencer agrafer ajouter aligner allumer amortir ancrer
    annoter aplanir appairer approvisionner arbitrer arroser aspirer assainir
    assecher assortir attester baliser balayer bloquer boucher bruler cadencer
    cadrer calfeutrer canaliser caraterise cartographier centraliser cercler
    chauffer chiffrer cintrer cisailler clouer coller colmater colorer combiner
    commuter compacter composter concasser concevoir conditionner confier
    confectionner conformer congeler consigner contenir contourner convoyer
    couler couper coudre creuser cribler cuire debiter debloquer debrancher
    decaper decouper decrocher degager degraisser deleguer demarquer demouler
    denuder depanner depister deposer derouler dessiner detartrer detecter
    detourner devisser diluer diriger dispatcher dissoudre doser doubler ebavurer
    ecarter echanger eclaircir ecoper effiler egaliser elaguer emboiter emonder
    empiler encastrer encoller enduire enfouir engager enlever entailler enrober
    entamer epandre eplucher equarrir essuyer etaler etancher etayer etiqueter
    evacuer evider exposer extraire fendre ferrer filtrer finir fixer forer former
    fraiser frapper fusionner gainer galvaniser garnir gaufrer geler goudronner
    graisser graver griller habiller hacher hisser homogeneiser huiler humidifier
    imperméabiliser imprimer incliner incorporer injecter inserer isoler jauger
    javelliser jointoyer laminer laquer laver lester lever lisser lubrifier
    malaxer manier marquer masquer mastiquer mesurer meuler mixer modeler mouler
    moudre nettoyer niveler nouer numeroter obturer ourler paletiser paramétrer
    parer peler percer perforer permuter piloter pincer piquer planter platrer
    plier plomber poinconner polir pomper poncer ponter positionner poudrer
    pourvoir precher preleve prelever presser propulser purger quadriller
    rabattre raccorder racler radier raffiner rainurer ramoner raper rassembler
    ratisser reboucher recadrer recharger rechercher reconditionner rectifier
    recuperer redresser refroidir regarnir regler rehausser rejointoyer relier
    remblayer remorquer remouler renover repasser reperer replier repolir
    repositionner reprofiler resserrer retoucher revetir riveter rogner rouler
    sabler saler sceller scier secher segmenter semer separer serrer siphonner
    solidariser souffler soulever soutirer stabiliser steriliser stratifier
    surfacer suspendre tailler tamiser tamponner tapisser tarauder teindre
    tendre tester tisser tordre torsader tracer tremper tresser tricoter tronconner
    truelle vaporiser vernir vidanger vider visser vulcaniser zinguer visiter
    """.split()
)

ACTION_VERBS_EN: frozenset[str] = frozenset(
    """
    accept access accompany accomplish account achieve acquire act adapt add address adhere
    adjust administer advance advise advocate aid align allocate analyse analyze answer
    anticipate apply appraise approve arrange articulate assemble assess assign assist
    attend audit augment authorize automate balance book brief broaden budget build
    calculate calibrate capture carry catalogue categorize certify chair champion change
    check clarify clean clear close coach collaborate collect combine commission communicate
    compare compile complete comply compose compute conduct configure confirm connect
    consolidate construct consult contact contribute control convert convey coordinate copy
    correct counsel create cultivate customize cut deal debug decide deliver demonstrate
    deploy design detect determine develop diagnose direct disassemble discuss dispatch
    dispense display distribute document draft drive edit educate elaborate embed enable
    encourage enforce engage enhance enrich ensure enter equip escalate establish estimate
    evaluate examine execute exercise expand expedite explain explore export facilitate
    file fill filter finalize find fit fix follow forecast format formulate foster
    gather generate greet guide handle help highlight hire host identify illustrate
    implement import improve include incorporate index inform initiate innovate inspect
    install instruct integrate interact interpret interview introduce inventory investigate
    invoice issue join judge justify keep label launch lead learn lift liaise list load
    locate log maintain manage manipulate map market measure mediate meet mentor merge
    migrate mitigate mix model modify monitor motivate move navigate negotiate notify
    observe obtain offer onboard operate optimize orchestrate order organise organize
    oversee pack package participate partner perform pilot place plan populate post
    practice prepare prescribe present preserve prevent prioritize process procure produce
    program promote proofread propose protect provide publish pull purchase pursue push
    quantify query quote raise reach react read realize rebuild receive recognize recommend
    reconcile record recruit reduce refer refine register regulate reinforce relay release
    remove render renew repair replace reply report represent request require research
    resolve respond restock restore retain retrieve review revise rotate route run
    safeguard sample sanitize satisfy save scan schedule screen search secure segment
    leverage exhibit patrol nurture grow attract switch price guard tidy box unbox
    break focus show mentor champion escort empower entrust drywall paint weld
    sweep mop vacuum shelve greet chart triage bathe feed dress lift
    achieve advertise advise allocate amend analyse annotate apportion arbitrate
    archive ascertain assemble attach attend bill blend bolt brew broadcast
    calibrate canvass carve cascade chase circulate cite claim clarify classify
    coach collate comment commission compose conclude connect consolidate convene
    convert convince cook cost count craft credit curate debrief decorate defuse
    deliver demolish deposit derive detail devise diarise digitise dilute dispose
    disseminate dissect distil draft drill dry dust embed emboss enact endorse
    engrave enrol enter erect escalate evacuate excavate exchange extract fabricate
    fasten fetch finish forge frame fund furnish gauge glue grade grind harvest
    heat hoist hone illustrate immunise import imprint incubate inflate ingest
    inject inscribe insulate interlock invoice iron itemise knead lacquer laminate
    landscape lather layer lease lecture license line liquidate lubricate machine
    mail mark mask mediate melt mend mill mine mould mount mow nail navigate
    notarise notate obtain outline overhaul oversee pace pair panel park paste
    patch pave peel perforate photograph pick pipe pivot plaster plate plow plumb
    polish position pour prime print prune pump punch quarantine rake rally ramp
    rate ration reassemble rebrand recalibrate reclaim reconfigure recondition
    redact redesign redirect refill refit refurbish regrade rehearse reimburse
    reinstall relabel reload relocate remodel rename repaint repave replenish
    reposition reprint reroute resample reschedule reseal reset resize restrain
    resurface retool retrofit reweigh rewire rinse rivet roast roll sand saw scale
    scoop scrape screw scrub seal season segregate serve sew sharpen shred sieve
    sift sign simulate sketch slice smooth solder sow spray spread sprinkle
    stabilise stain staple steam steer sterilise stir stitch strain strip suture
    swap tabulate tag tally tape taper thread tile till tow trace trim tutor twist
    type unclog underwrite unpack unroll upholster vacuum vet vouch wash water
    weave weigh whisk winch wipe wire wrap
    select sell send serve service set setup share ship simplify solve sort source specify
    staff standardize stock store streamline strengthen structure submit summarize supervise
    supply support survey sustain sweep synthesize take teach test track train transcribe
    transfer transform translate transport travel treat triage troubleshoot tune uncover
    understand undertake unify unload unpack update upgrade upload use utilize validate
    verify visit weld welcome work write
    """.split()
)

ACTIVITY_NOUNS: frozenset[str] = frozenset(
    """
    accueil administration affichage aide ajustement amenagement analyse animation
    approvisionnement archivage assemblage assistance suivi supervision surveillance
    classement collecte communication conception conduite confection conseil conservation
    consolidation construction controle coordination creation deploiement developpement
    diagnostic diffusion distribution documentation ecriture edition elaboration emballage
    encadrement enregistrement enseignement entreposage entretien evaluation execution
    expedition exploitation fabrication facturation fermeture formation gestion identification
    implantation impression information inspection installation integration inventaire
    livraison maintenance manipulation manutention mise montage nettoyage optimisation
    organisation ouverture participation peinture planification preparation presentation
    prevention production programmation promotion realisation reception recherche recrutement
    redaction reglage remplacement renouvellement reparation reponse representation
    resolution saisie securisation selection service soudure soutien standardisation
    stockage structuration suivi tenue traduction traitement transformation transport
    tri utilisation validation vente verification
    administration analysis archiving assembly assessment assistance billing bookkeeping
    booking cleaning coaching collection communication compilation configuration coordination
    creation delivery deployment design development diagnosis dispatch dispensing distribution
    documentation education evaluation execution filing fitting handling implementation
    inspection installation instruction integration inventory invoicing lensometry
    maintenance management manufacturing mentoring monitoring negotiation onboarding
    operation optimization organization oversight packaging painting planning preparation
    processing procurement production programming promotion provision purchasing reception
    reconciliation recording recruitment repair repairs reporting research resolution
    restocking review scheduling screening selection servicing shipping sorting sourcing
    stocking storage supervision support testing tracking training transcription translation
    transport troubleshooting validation verification welding writing
    """.split()
)


# ===========================================================================
# Formes conjuguées
# ===========================================================================

def strip_accents(text: str) -> str:
    """Minuscules, sans accents, apostrophes droites : "L’été" -> "l'ete"."""
    text = text.lower().replace("’", "'").replace("œ", "oe")
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


# --- français : verbes réguliers (terminaisons ajoutées au radical) ----------
ENDINGS_ER = "er e es ent ons ez ant ait aient era eront erait erez ee ees".split()
ENDINGS_IR = "ir is it issent issant issons issez ie ies ira iront issait".split()
ENDINGS_RE = ["re", "", "s", "t", "ent", "ons", "ez", "ant", "u", "ue", "us", "ues", "ra", "ront", "ait"]
SILENT_ENDINGS = ["e", "es", "ent", "era", "eront", "erait", "erez"]

# --- français : verbes irréguliers, par famille ------------------------------
# clé = fin de l'infinitif ; valeur = formes conjuguées de cette fin.
# Exemple : "mettre" couvre aussi permettre, soumettre, transmettre, remettre...
IRREGULAR_FR = {
    "mettre": "mettre met mets mettent mettant mis mise mises mettra mettait",
    "prendre": "prendre prend prends prennent prenant pris prise prises prendra prenait",
    "tenir": "tenir tient tiens tiennent tenant tenu tenue tenus tiendra tenait",
    "venir": "venir vient viens viennent venant venu venue venus viendra venait",
    "faire": "faire fais fait faite faites font fera feront faisant faisait",
    "voir": "voir voit vois voient voyant vu vue vus verra voyait",
    "cevoir": "cevoir coit cois coivent cevant cu cue cus cues cevra cevait",
    "uire": "uire uit uis uisent uisant uite uites uira uisait",
    "indre": "indre int ins ignent ignant inte intes indra ignait",
    "soudre": "soudre sout sous soudent solvent soudant solvant solu solue soudra",
    "crire": "crire crit crits crivent crivant crite crites crira crivait",
    "lire": "lire lit lis lisent lisant lu lue lus lues lira lisait",
    "suivre": "suivre suit suis suivent suivant suivi suivie suivis suivies suivra suivait",
    "ouvrir": "ouvrir ouvre ouvres ouvrent ouvrant ouvert ouverte ouverts ouvertes ouvrira ouvrait",
    "offrir": "offrir offre offres offrent offrant offert offerte offerts offertes offrira offrait",
    "dire": "dire dit dis disent disant dite dites dira disait",
    "naitre": "naitre nait nais naissent naissant nu nue nus nues naitra naissait",
    "querir": "querir quiert quierent querant quis quise quises querra",
}


def fr_verb_forms(infinitive: str) -> set:
    """Toutes les formes conjuguées usuelles d'un verbe français (sans accents)."""
    # La famille la plus spécifique l'emporte : "recevoir" -> "cevoir", pas "voir".
    for ending in sorted(IRREGULAR_FR, key=len, reverse=True):
        if infinitive.endswith(ending):
            stem = infinitive[:-len(ending)]
            return {stem + form for form in IRREGULAR_FR[ending].split()}

    stem = infinitive[:-2]
    if infinitive.endswith("er"):
        forms = {stem + e for e in ENDINGS_ER}
        if stem[-1:] in ("l", "t"):      # appeler -> appelle, etiqueter -> etiquette
            forms |= {stem + stem[-1] + e for e in SILENT_ENDINGS}
        if stem.endswith("y"):           # envoyer -> envoie
            forms |= {stem[:-1] + "i" + e for e in SILENT_ENDINGS}
        if stem.endswith("g"):           # diriger -> dirigeant, dirigeons
            forms |= {stem + "eant", stem + "eons", stem + "ea"}
        return forms
    if infinitive.endswith("ir"):
        return {stem + e for e in ENDINGS_IR}
    if infinitive.endswith("re"):
        return {stem + e for e in ENDINGS_RE}
    return {infinitive}


def en_verb_forms(base: str) -> set:
    """Formes usuelles d'un verbe anglais : manage -> manages, managing, managed."""
    forms = {base, base + "s", base + "es", base + "ing", base + base[-1] + "ing",
             base + "ed", base + base[-1] + "ed"}
    if base.endswith("e"):
        forms |= {base + "d", base[:-1] + "ing"}
    if base.endswith("y"):
        forms |= {base[:-1] + "ies", base[:-1] + "ied"}
    return forms


# Mots qui ressemblent à un verbe conjugué mais sont d'abord des noms
# ("suivi", "entretien", "training"...) : on ne les compte pas comme verbes.
EXCLUDED_NOUNS = frozenset(strip_accents(noun) for noun in ACTIVITY_NOUNS)


@lru_cache(maxsize=None)
def verb_forms() -> frozenset:
    """Ensemble de toutes les formes verbales reconnues (calculé une seule fois)."""
    forms, base_forms = set(), set()
    for verb in ACTION_VERBS_FR:
        base_forms.add(strip_accents(verb))
        forms |= fr_verb_forms(strip_accents(verb))
    for verb in ACTION_VERBS_EN:
        base_forms.add(strip_accents(verb))
        forms |= en_verb_forms(strip_accents(verb))
    # La forme de base reste un verbe même si c'est aussi un nom ("Support the
    # team", "Review the plans", "Work with engineers") : on n'exclut que les
    # formes dérivées qui sont d'abord des noms ("suivi", "entretien", "training").
    return frozenset((forms - EXCLUDED_NOUNS) | base_forms)


# ===========================================================================
# Détection
# ===========================================================================

WORDS_TO_SKIP = {"se"}   # "se charger de..." : le verbe est le mot suivant
LEADING_ELISION = re.compile(r"^(?:[cdjlmnst]|qu|jusqu|lorsqu|puisqu)'")


def first_word(task: str) -> str:
    """
    Premier mot de la tâche, en minuscules et sans accents, sans élision ni "se" :
    "L'acheter" -> "acheter", "S'assurer" -> "assurer", "se charger" -> "charger".
    """
    words = strip_accents(task).split()
    while words and re.sub(r"[^a-z']", "", words[0]) in WORDS_TO_SKIP:
        words.pop(0)
    if not words:
        return ""
    word = re.sub(r"^[^a-z']+", "", words[0])       # puces, guillemets, parenthèses
    word = LEADING_ELISION.sub("", word).replace("-", "")
    return re.match(r"[a-z]*", word).group()


def starts_with_verb(task: str) -> bool:
    return first_word(task) in verb_forms()
