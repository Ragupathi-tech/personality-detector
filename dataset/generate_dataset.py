import pandas as pd
import random
import os

def generate_synthetic_data(num_samples=1500):
    """
    Generate synthetic textual data mapped to Big Five personality traits
    for demonstration and beginner-friendly immediate execution.
    """
    traits = ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness', 'Neuroticism']
    
    # Simple templates mapping to traits to give the ML model some pattern to learn
    templates = {
        'Openness': [
            "I love trying out new ideas and exploring art.",
            "I am deeply moved by poetry and beautiful scenery.",
            "I enjoy philosophical discussions and abstract concepts.",
            "Traveling to unknown places excites me.",
            "I constantly think about the mysteries of the universe.",
            "I am very creative and enjoy discovering new hobbies."
        ],
        'Conscientiousness': [
            "I always keep my desk organized and stick to a schedule.",
            "I complete my tasks well before the deadline.",
            "I pay attention to details and double-check my work.",
            "I like to have a clear plan for my day.",
            "I am very reliable and dutiful at my job.",
            "Being prepared is one of my strongest traits."
        ],
        'Extraversion': [
            "I love being the center of attention at parties.",
            "Talking to strangers energizes me.",
            "I usually start conversations when I meet new people.",
            "I enjoy attending large social gatherings.",
            "I am very talkative and enthusiastic.",
            "I am highly social and prefer being around a lively crowd."
        ],
        'Agreeableness': [
            "I always try to help others when they are in need.",
            "I sympathize with people's feelings easily.",
            "I avoid arguing and prefer harmony.",
            "I care deeply about the well-being of my friends.",
            "I am known for being kind and cooperative.",
            "Making sure everyone is comfortable is important to me."
        ],
        'Neuroticism': [
            "I often feel stressed out and anxious about the future.",
            "My mood changes very quickly for no apparent reason.",
            "I worry about things that others seem to ignore.",
            "I easily get upset when things don't go my way.",
            "I feel overwhelmed by responsibilities.",
            "I tend to panic when faced with unexpected challenges."
        ]
    }
    
    data = []
    
    # Generate variations
    for _ in range(num_samples):
        trait = random.choice(traits)
        base_sentence = random.choice(templates[trait])
        
        # Add a bit of noise / variation to make text semi-unique
        noise_words = [
            " actually,", " to be honest,", " sometimes", " I think", 
            " definitely", " basically,", " in my opinion,", " you know,"
        ]
        noise = random.choice(noise_words)
        
        # Randomly insert noise to make it slightly varied
        if random.random() > 0.5:
            # lowercased to match realistic text entry better
            text = (base_sentence.replace("I ", f"i{noise} ")).lower()
        else:
            text = (base_sentence + noise).lower()
            
        data.append({
            'text': text,
            'personality_trait': trait
        })
        
    df = pd.DataFrame(data)
    
    # Save the dataset relative to the location of the script
    current_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(current_dir, 'personality_dataset.csv')
    df.to_csv(output_path, index=False)
    print(f"Generated synthetic dataset with {num_samples} records at: {output_path}")

if __name__ == "__main__":
    generate_synthetic_data(1500)
