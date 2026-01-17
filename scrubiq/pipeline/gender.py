"""Gender inference for entity tracking.

Simple heuristic-based gender inference for names to support
pronoun resolution in the EntityGraph.

This is NOT for gender classification of people - it's purely
for linguistic pronoun resolution (he/she/they).
"""

import re
from typing import Optional, Set


# Common name → gender mappings (US Census + international)
# These are statistical associations for pronoun resolution only
MALE_NAMES: Set[str] = {
    # Top US male names
    "james", "john", "robert", "michael", "william", "david", "richard",
    "joseph", "thomas", "charles", "christopher", "daniel", "matthew",
    "anthony", "mark", "donald", "steven", "paul", "andrew", "joshua",
    "kenneth", "kevin", "brian", "george", "timothy", "ronald", "edward",
    "jason", "jeffrey", "ryan", "jacob", "gary", "nicholas", "eric",
    "jonathan", "stephen", "larry", "justin", "scott", "brandon", "benjamin",
    "samuel", "raymond", "gregory", "frank", "alexander", "patrick", "jack",
    "dennis", "jerry", "tyler", "aaron", "jose", "adam", "nathan", "henry",
    "douglas", "zachary", "peter", "kyle", "noah", "ethan", "jeremy",
    "walter", "christian", "keith", "roger", "terry", "austin", "sean",
    "gerald", "carl", "harold", "dylan", "arthur", "lawrence", "jordan",
    "jesse", "bryan", "billy", "bruce", "gabriel", "joe", "logan", "albert",
    "willie", "alan", "eugene", "russell", "vincent", "philip", "bobby",
    "johnny", "bradley", "roy", "ralph", "eugene", "randy", "wayne",
    "howard", "carlos", "victor", "martin", "louis", "harry", "fred",
    # Common international
    "mohammed", "muhammad", "ahmed", "ali", "omar", "hassan", "hussein",
    "carlos", "juan", "luis", "miguel", "jorge", "pedro", "francisco",
    "antonio", "manuel", "rafael", "sergio", "fernando", "ricardo",
    "hans", "klaus", "franz", "wolfgang", "heinrich", "fritz", "karl",
    "jean", "pierre", "michel", "jacques", "philippe", "francois",
    "giovanni", "marco", "giuseppe", "luigi", "francesco", "andrea",
    "ivan", "dimitri", "vladimir", "sergei", "nikolai", "alexander",
    "raj", "amit", "rahul", "vijay", "kumar", "anil", "suresh",
    "wei", "ming", "jian", "chen", "wang", "zhang", "li",
    "bob", "jim", "tom", "bill", "mike", "dave", "steve", "dan", "matt",
    "ben", "sam", "nick", "chris", "alex", "max", "jake", "luke", "zach",
}

FEMALE_NAMES: Set[str] = {
    # Top US female names  
    "mary", "patricia", "jennifer", "linda", "barbara", "elizabeth",
    "susan", "jessica", "sarah", "karen", "lisa", "nancy", "betty",
    "margaret", "sandra", "ashley", "kimberly", "emily", "donna", "michelle",
    "dorothy", "carol", "amanda", "melissa", "deborah", "stephanie",
    "rebecca", "sharon", "laura", "cynthia", "kathleen", "amy", "angela",
    "shirley", "anna", "brenda", "pamela", "emma", "nicole", "helen",
    "samantha", "katherine", "christine", "debra", "rachel", "carolyn",
    "janet", "catherine", "maria", "heather", "diane", "ruth", "julie",
    "olivia", "joyce", "virginia", "victoria", "kelly", "lauren", "christina",
    "joan", "evelyn", "judith", "megan", "andrea", "cheryl", "hannah",
    "jacqueline", "martha", "gloria", "teresa", "ann", "sara", "madison",
    "frances", "kathryn", "janice", "jean", "abigail", "alice", "judy",
    "sophia", "grace", "denise", "amber", "doris", "marilyn", "danielle",
    "beverly", "isabella", "theresa", "diana", "natalie", "brittany",
    "charlotte", "marie", "kayla", "alexis", "lori", "jane", "ella",
    # Common international
    "fatima", "aisha", "mariam", "zainab", "khadija", "amina",
    "maria", "ana", "carmen", "rosa", "lucia", "elena", "isabel",
    "ingrid", "helga", "greta", "anna", "maria", "eva", "elisabeth",
    "marie", "sophie", "claire", "isabelle", "charlotte", "camille",
    "giulia", "francesca", "chiara", "valentina", "alessandra",
    "olga", "natasha", "tatiana", "svetlana", "irina", "elena",
    "priya", "neha", "pooja", "anjali", "sunita", "kavita",
    "mei", "ling", "xiao", "yan", "hong", "jing", "hui",
    "kate", "jenny", "meg", "sue", "beth", "kim", "jen", "jess",
    "emma", "sophie", "chloe", "mia", "ava", "lily", "zoe", "ella",
}

# Title/honorific patterns
MALE_TITLES = re.compile(r'^(mr\.?|sir|lord|master)\s+', re.I)
FEMALE_TITLES = re.compile(r'^(mrs\.?|ms\.?|miss|madam|lady|dame)\s+', re.I)

# Suffix patterns
MALE_SUFFIXES = re.compile(r',?\s+(jr\.?|sr\.?|ii|iii|iv|esq\.?)$', re.I)


def infer_gender(name: str) -> Optional[str]:
    """
    Infer likely gender from a name for pronoun resolution.
    
    This is a linguistic heuristic, not a gender classification.
    Used to resolve "he"/"she" pronouns in coreference.
    
    Args:
        name: Full name or partial name
        
    Returns:
        "M" for masculine, "F" for feminine, None if unknown
    """
    if not name:
        return None
    
    name_clean = name.strip()
    
    # Check titles first (most reliable)
    if MALE_TITLES.match(name_clean):
        return "M"
    if FEMALE_TITLES.match(name_clean):
        return "F"
    
    # Remove titles and suffixes for name lookup
    name_clean = MALE_TITLES.sub('', name_clean)
    name_clean = FEMALE_TITLES.sub('', name_clean)
    name_clean = MALE_SUFFIXES.sub('', name_clean)
    
    # Extract first name (most reliable for gender)
    parts = name_clean.split()
    if not parts:
        return None

    first_name = parts[0].lower().strip('.')

    # Check against name lists
    if first_name in MALE_NAMES:
        return "M"
    if first_name in FEMALE_NAMES:
        return "F"

    # Handle hyphenated names like "Mary-Jane" - check first component
    if '-' in first_name:
        first_component = first_name.split('-')[0]
        if first_component in MALE_NAMES:
            return "M"
        if first_component in FEMALE_NAMES:
            return "F"
    
    # Check for common patterns
    # Names ending in -a are often female (but not always: Joshua, Andrea for men)
    # Names ending in -son, -ton are often male
    # This is very rough and should not override explicit signals
    
    return None


def infer_gender_from_context(name: str, context: str) -> Optional[str]:
    """
    Infer gender from surrounding context.
    
    Looks for pronoun usage near the name that indicates gender.
    
    Args:
        name: The name to infer gender for
        context: Surrounding text (50-100 chars each side)
        
    Returns:
        "M", "F", or None
    """
    if not context:
        return infer_gender(name)
    
    context_lower = context.lower()
    name_lower = name.lower()
    
    # Find name position
    pos = context_lower.find(name_lower)
    if pos == -1:
        return infer_gender(name)
    
    # Get text after name (pronouns often follow)
    after = context_lower[pos + len(name):pos + len(name) + 50]
    
    # Look for pronoun patterns
    male_patterns = [
        r'\bhe\b', r'\bhis\b', r'\bhim\b', r'\bhimself\b',
        r'\bfather\b', r'\bson\b', r'\bbrother\b', r'\bhusband\b',
        r'\bmale\b', r'\bman\b', r'\bboy\b', r'\bgentleman\b',
    ]
    female_patterns = [
        r'\bshe\b', r'\bher\b', r'\bhers\b', r'\bherself\b',
        r'\bmother\b', r'\bdaughter\b', r'\bsister\b', r'\bwife\b',
        r'\bfemale\b', r'\bwoman\b', r'\bgirl\b', r'\blady\b',
    ]
    
    male_score = sum(1 for p in male_patterns if re.search(p, after))
    female_score = sum(1 for p in female_patterns if re.search(p, after))
    
    if male_score > female_score:
        return "M"
    if female_score > male_score:
        return "F"
    
    # Fall back to name-based inference
    return infer_gender(name)


def is_name_entity_type(entity_type: str) -> bool:
    """Check if entity type is a name type that supports gender."""
    return entity_type in {
        "NAME", "NAME_PATIENT", "NAME_PROVIDER", "NAME_RELATIVE", "PERSON"
    }
