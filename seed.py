from matcher import PropertyMatcher
import random

DISTRICTS = ['Центральный', 'Северный', 'Южный', 'Западный', 'Восточный', 'Северо-Восточный']
PROPERTY_TYPES = ['apartment', 'house', 'studio']
RENOVATIONS = ['none', 'cosmetic', 'euro', 'designer']

def generate_sample_properties(count=100):
    matcher = PropertyMatcher()
    
    for i in range(count):
        property_data = {
            'price': random.randint(2000000, 15000000),
            'district': random.choice(DISTRICTS),
            'rooms': random.randint(1, 4),
            'area': random.randint(30, 120),
            'property_type': random.choice(PROPERTY_TYPES),
            'floor': random.randint(1, 25),
            'total_floors': random.randint(5, 25),
            'renovation': random.choice(RENOVATIONS),
            'has_balcony': random.choice([True, False]),
            'has_parking': random.choice([True, False]),
            'has_elevator': random.choice([True, False])
        }
        
        try:
            matcher.add_property(property_data)
            if i % 100 == 0:  # Print every 100th property
                print(f"Added property: {property_data['rooms']}-room in {property_data['district']} for {property_data['price']:,} руб")
        except Exception as e:
            print(f"Error adding property: {e}")
    
    print(f"Successfully added {count} sample properties")

if __name__ == '__main__':
    generate_sample_properties(2000)
