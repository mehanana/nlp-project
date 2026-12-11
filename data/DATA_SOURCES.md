# Data Sources

## Birkbeck spelling error corpus (misspellings, label 1)
- Source: https://titan.dcs.bbk.ac.uk/~roger/corpora.html
- Author: Roger Mitton, Birkbeck, University of London
- File used: Birkbeck subset, saved as data/raw/birkbeck/birkbeck.dat
- Downloaded: 10/27/26

## Forenames and Surnames with Gender and Country (names, label 0)
- Source: https://www.kaggle.com/datasets/erpel1/forenames-and-surnames-with-gender-and-country
- Author: erpel1 (Kaggle)
- License: Apache License 2.0 (see LICENSE.txt in the Kaggle download)
- Files used: forenames.csv, country_codes.csv (surnames.csv downloaded but not used)
- Location: data/raw/names/
- Downloaded: 10/27/26

## Notes
- data/raw/ is gitignored. Each groupmate downloads both datasets into the paths above.
- Region mapping for country codes is in configs/preprocess.yaml.