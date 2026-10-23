"""Filtre git : retire sorties et compteurs d'execution d'un notebook lu sur stdin (ecrit sur stdout).
Le notebook de travail garde ses sorties ; seule la version committee est nettoyee. Activation, une fois
par clone (le .gitattributes du depot associe deja *.ipynb a ce filtre) :
    git config filter.nbstrip.clean "python3 nbstrip.py"
"""
import json
import sys

nb = json.load(sys.stdin)
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        cell['outputs'] = []
        cell['execution_count'] = None
    cell.get('metadata', {}).pop('execution', None)
json.dump(nb, sys.stdout, indent=1, ensure_ascii=False)
sys.stdout.write('\n')
