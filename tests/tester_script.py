from chief_resident import Redactor

r = Redactor(coreference=True)

# Check state
print(f"Unlocked: {getattr(r, '_unlocked', 'N/A')}")
print(f"Detectors: {r._detectors}")
print(f"Store: {r._store}")

# Find unlock method
print([m for m in dir(r) if not m.startswith('_')])