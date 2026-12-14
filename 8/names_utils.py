
from names_dataset import NameDataset
from unidecode import unidecode

def get_names():
    
    def _extract_names(names_dict, country):
        return names_dict[country]['F'], names_dict[country]['M']
    
    nd = NameDataset()
    
    pl_females, pl_males = _extract_names(nd.get_top_names(n=1_000_000, country_alpha2='PL'), 'PL')
    us_females, us_males = _extract_names(nd.get_top_names(n=1_000_000, country_alpha2='US'), 'US')
    es_females, es_males = _extract_names(nd.get_top_names(n=1_000_000, country_alpha2='ES'), 'ES')
    de_females, de_males  = _extract_names(nd.get_top_names(n=1_000_000, country_alpha2='DE'), 'DE')

    dicts = [
        (pl_females, 'PL', 'F'), (pl_males, 'PL', 'M'),
        (us_females, 'US', 'F'), (us_males, 'US', 'M'),
        (es_females, 'ES', 'F'), (es_males, 'ES', 'M'),
        (de_females, 'DE', 'F'), (de_males, 'DE', 'M'),
    ]
    
    names_details = {}
    
    for raw_names, country, gender in dicts:
        for name in raw_names:
            processed_name = unidecode(name).upper()

            if any(letter in ['.', '-', '`', ' ', "'"] for letter in processed_name):
                continue
            
            if processed_name not in names_details:
                names_details[processed_name] = [(country, gender)]
            else:
                names_details[processed_name].append((country, gender))
            
    return [ (name, genders) for name, genders in names_details.items() ]


def get_longest_name(names):
    longest_name = ''
    for name, _ in names:
        if len(name) > len(longest_name):
            longest_name = name
            
    return longest_name


def get_distinct_signs(names):
    distinct_signs = set()
    for name, _ in names:
        for char in name:
            distinct_signs.add(char)
            
    return distinct_signs


def get_token_dicts(names):
    distinct_letters = get_distinct_signs(names)
    
    letter_to_token = {letter: i+1 for i, letter in enumerate(distinct_letters)}

    letter_to_token["[BOS]"] = 0
    letter_to_token["[EOS]"] = len(letter_to_token)
    letter_to_token["[PAD]"] = len(letter_to_token)
    
    token_to_letter = {index: letter for letter, index in letter_to_token.items()}
    
    return letter_to_token, token_to_letter

        
def names_overview(names):
    print("Names count: ", len(names))
    
    distinct_signs = get_distinct_signs(names)

    print("\nDistinct signs in names:")
    print(distinct_signs)
    print("Distinct names count: ", len(distinct_signs))
    
    longest_name = get_longest_name(names)
            
    print("\nLongest name: ", longest_name)
    print("Length: ", len(longest_name))
            
    
def divide_genders(names):
    females, males = [], []
    
    for name, gender_countries in names:
        is_male = any(gender == 'M' for _, gender in gender_countries)
        is_female = any(gender == 'F' for _, gender in gender_countries)
        
        if is_male:
            males.append(name)
        if is_female:
            females.append(name)
    
    return females, males
        
        
        
    
def get_gender_sets(names, train_indices, dev_indices, test_indices):
    train_females, train_males = [], []
    dev_females, dev_males = [], []
    test_females, test_males = [], []
    
    for i, (name, genders_countries) in enumerate(names):
        is_male = any(gender == 'M' for _, gender in genders_countries)
        is_female = any(gender == 'F' for _, gender in genders_countries)
                        
        if i in train_indices:
            if is_male:
                train_males.append(name)
            if is_female:
                train_females.append(name)
                
        elif i in dev_indices:
            if is_male:
                dev_males.append(name)
            if is_female:
                dev_females.append(name)
                
        elif i in test_indices:
            if is_male:
                test_males.append(name)
            if is_female:
                test_females.append(name)
                
    return (train_females, train_males), (dev_females, dev_males), (test_females, test_males)   
                        

def prepare_gender_pairs(females, males):
    pairs = []
    
    min_len = min(len(females), len(males))
    
    for i in range(min_len):
        pairs.append((females[i], males[i]))
        
    return pairs
