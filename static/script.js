document.addEventListener('DOMContentLoaded', () => {
    const analyzeBtn = document.getElementById('analyze-btn');
    const textInput = document.getElementById('text-input');
    const loadingDiv = document.getElementById('loading');
    const resultsSection = document.getElementById('results');
    const errorMessage = document.getElementById('error-message');
    const primaryTraitSpan = document.getElementById('primary-trait');
    const traitBarsContainer = document.querySelector('.trait-bars');

    analyzeBtn.addEventListener('click', async () => {
        const text = textInput.value.trim();
        
        if (!text) {
            showError("Please enter some text before analyzing.");
            return;
        }

        // Hide old results/errors and show loading
        resultsSection.classList.add('hidden');
        errorMessage.classList.add('hidden');
        loadingDiv.classList.remove('hidden');
        analyzeBtn.disabled = true;

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ text: text })
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || "An error occurred during prediction.");
            }

            renderResults(data);
        } catch (error) {
            showError(error.message);
        } finally {
            loadingDiv.classList.add('hidden');
            analyzeBtn.disabled = false;
        }
    });

    function showError(msg) {
        errorMessage.textContent = msg;
        errorMessage.classList.remove('hidden');
    }

    function renderResults(data) {
        // Set Primary Trait
        primaryTraitSpan.textContent = data.prediction;

        // Clear old bars
        traitBarsContainer.innerHTML = '';

        // Add dynamically based on probabilities
        const probabilities = data.probabilities;
        
        let delay = 0;
        
        for (const [trait, percent] of Object.entries(probabilities)) {
            // Create elements
            const row = document.createElement('div');
            row.className = 'trait-row';

            const labelContainer = document.createElement('div');
            labelContainer.className = 'trait-label-container';

            const nameSpan = document.createElement('span');
            nameSpan.className = 'trait-name';
            nameSpan.textContent = trait;

            const percentSpan = document.createElement('span');
            percentSpan.className = 'trait-percentage';
            percentSpan.textContent = `${percent}%`;

            labelContainer.appendChild(nameSpan);
            labelContainer.appendChild(percentSpan);

            const track = document.createElement('div');
            track.className = 'progress-track';

            const fill = document.createElement('div');
            fill.className = 'progress-fill';
            
            // Set dynamic color intensity based on trait probability placement
            if (percent > 50) {
                fill.style.background = 'linear-gradient(90deg, #ec4899, #f43f5e)';
            } else if (percent > 20) {
                fill.style.background = 'linear-gradient(90deg, #6366f1, #8b5cf6)';
            } else {
                fill.style.background = 'linear-gradient(90deg, #3b82f6, #0ea5e9)';
            }

            track.appendChild(fill);

            row.appendChild(labelContainer);
            row.appendChild(track);
            traitBarsContainer.appendChild(row);

            // Animate width after a slight delay to allow DOM render
            setTimeout(() => {
                fill.style.width = `${percent}%`;
            }, 50 + delay);
            
            delay += 100; // Staggered animation
        }

        resultsSection.classList.remove('hidden');
        
        // Smooth scroll to results
        resultsSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
});
