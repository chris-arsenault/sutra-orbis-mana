"""The initial edition set: the only editions the Databricks jobs load, embed or parse.

The research may not yield usable results, so the corpus is built only as far as the
explorations need. Every job's edition selection defaults to this set and refuses editions
outside it, and every slice lies inside it. Adding an edition here is a reviewed change; the
rest of the registry (sutra/sources) stays unloaded until the research justifies it.

DEVELOPMENT is where methods are built and tuned. HELD_OUT holds other works, kept apart so
tuning never reaches them. Both mix narrative (creation, flood, hero and origin texts across
traditions) with sayings, hymns, spells and teaching; pair originals with English translations
(threads carried back onto the original, translation stability); and keep duplicate
translations as near-duplicate controls.
"""

from .sources import EDITIONS

TABLETS = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII")
GILGAMESH = tuple(f"ebl-4-{t}-en" for t in TABLETS)
ENUMA_ELISH = tuple(f"ebl-2-{t}-en" for t in TABLETS[:7])

DEVELOPMENT = (
    "gen-jps", "wlc-genesis", "kjva-genesis",            # Genesis: JPS, Hebrew, KJV
    *GILGAMESH,                                          # Gilgamesh, English
    "tlg001-hesiod-en", "tlg001-hesiod-grc",             # Theogony
    "popol",                                             # Popol Vuh
    "nihongi1",                                          # Nihon Shoki, volume 1
    "prose-edda",
    "bundahishn",
    "mn-en", "mn-pli",                                   # The Noble Quest (MN 26)
    "dhammapada",
    "mark", "kjva-mark", "tr-mark",                      # Mark: two English, Greek
    "q-pick",                                            # Qur'an, Pickthall
    "dao",
    "analects-legge",
    "dead",                                              # Book of the Dead
    "gita-arnold",
    "john-mandaean",                                     # Mandaean Book of John
    "uttara-jacobi",                                     # Uttarajjhāyā
)

HELD_OUT = (
    "jps-exodus", "wlc-exodus",
    "ebl-1-I-en",                                        # Atrahasis, tablet I
    *ENUMA_ELISH,
    "sumer",                                             # The Sumerian flood story
    "poetic-edda",
    "hymn-2",                                            # Homeric Hymn to Demeter
    "matt", "tr-matthew",
    "dn16-en", "dn16-pli",                               # The Great Passing (DN 16)
    "zhuangzi",
    "yasna",
)

INITIAL = frozenset(DEVELOPMENT + HELD_OUT)

if unknown := sorted(INITIAL - set(EDITIONS)):
    raise ValueError(f"Initial set names unknown editions: {unknown}")
if overlap := sorted(set(DEVELOPMENT) & set(HELD_OUT)):
    raise ValueError(f"Editions both in development and held out: {overlap}")
