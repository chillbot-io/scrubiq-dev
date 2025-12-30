#!/usr/bin/env python3
"""
Fix ground truth corpus to add missing PHI entities.

Issues found:
1. Missing AGE labels (75 instances)
2. Missing TIME labels (25 instances)  
3. Missing ROOM labels (10 instances)
4. NAME_FAMILY vs NAME_RELATIVE type mismatch (40 instances)

Run: python fix_ground_truth.py
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any

CORPUS_PATH = Path('tests/fixtures/ground_truth/corpus.json')
OUTPUT_PATH = Path('tests/fixtures/ground_truth/corpus_fixed.json')

# Patterns for missing PHI
AGE_PATTERN = re.compile(
    r'\b(?:Age|AGE)[:\s]+(\d{1,3})\b|'
    r'\b(\d{1,3})[-\s]*(?:year|yr)s?[-\s]*old\b',
    re.I
)

TIME_PATTERN = re.compile(
    r'\b(\d{1,2}:\d{2}(?::\d{2})?)\b'
)

ROOM_PATTERN = re.compile(
    r'\b(?:Room|Rm)[:\s#]+(\d+[A-Z]?)\b',
    re.I
)


def find_missing_entities(text: str, existing_entities: List[Dict]) -> List[Dict]:
    """Find entities in text that aren't already labeled."""
    existing_spans = {(e['start'], e['end']) for e in existing_entities}
    new_entities = []
    
    # Find missing AGE
    for m in AGE_PATTERN.finditer(text):
        start, end = m.start(), m.end()
        # Check if this overlaps any existing entity
        overlaps = any(
            not (end <= e_start or start >= e_end)
            for e_start, e_end in existing_spans
        )
        if not overlaps:
            new_entities.append({
                'start': start,
                'end': end,
                'text': m.group(),
                'entity_type': 'AGE',
                'category': 'demographic'
            })
    
    # Find missing TIME
    for m in TIME_PATTERN.finditer(text):
        start, end = m.start(), m.end()
        overlaps = any(
            not (end <= e_start or start >= e_end)
            for e_start, e_end in existing_spans
        )
        if not overlaps:
            # Skip times that are part of dates (e.g., "12/24/2025 21:58")
            # Check if preceded by a date-like pattern
            before = text[max(0, start-15):start]
            if re.search(r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\s*$', before):
                continue
            if re.search(r'\d{4}[/-]\d{1,2}[/-]\d{1,2}\s*$', before):
                continue
            
            new_entities.append({
                'start': start,
                'end': end,
                'text': m.group(),
                'entity_type': 'TIME',
                'category': 'date'
            })
    
    # Find missing ROOM
    for m in ROOM_PATTERN.finditer(text):
        start, end = m.start(), m.end()
        overlaps = any(
            not (end <= e_start or start >= e_end)
            for e_start, e_end in existing_spans
        )
        if not overlaps:
            new_entities.append({
                'start': start,
                'end': end,
                'text': m.group(),
                'entity_type': 'ROOM',
                'category': 'location'
            })
    
    return new_entities


def fix_entity_types(entities: List[Dict]) -> List[Dict]:
    """Fix entity type mismatches."""
    for e in entities:
        # NAME_FAMILY -> NAME_RELATIVE for consistency with patterns
        if e['entity_type'] == 'NAME_FAMILY':
            e['entity_type'] = 'NAME_RELATIVE'
    return entities


def main():
    print("Loading corpus...")
    with open(CORPUS_PATH) as f:
        data = json.load(f)
    
    samples = data['samples']
    total_added = {'AGE': 0, 'TIME': 0, 'ROOM': 0}
    total_type_fixes = 0
    
    print(f"Processing {len(samples)} samples...")
    
    for sample in samples:
        text = sample['text']
        entities = sample['entities']
        
        # Fix entity types
        old_types = [e['entity_type'] for e in entities]
        entities = fix_entity_types(entities)
        new_types = [e['entity_type'] for e in entities]
        total_type_fixes += sum(1 for o, n in zip(old_types, new_types) if o != n)
        
        # Find missing entities
        new_entities = find_missing_entities(text, entities)
        
        for ne in new_entities:
            total_added[ne['entity_type']] += 1
        
        # Add new entities and sort by start position
        entities.extend(new_entities)
        entities.sort(key=lambda e: e['start'])
        sample['entities'] = entities
    
    print(f"\nEntities added:")
    for etype, count in total_added.items():
        print(f"  {etype}: {count}")
    print(f"Entity types fixed (NAME_FAMILY -> NAME_RELATIVE): {total_type_fixes}")
    
    # Save fixed corpus
    print(f"\nSaving to {OUTPUT_PATH}...")
    with open(OUTPUT_PATH, 'w') as f:
        json.dump(data, f, indent=2)
    
    print("Done!")
    
    # Print summary
    total_entities = sum(len(s['entities']) for s in samples)
    print(f"\nFinal corpus: {len(samples)} samples, {total_entities} entities")


if __name__ == '__main__':
    main()
