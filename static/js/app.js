let currentImage = null;

function switchTab(tab) {
    document.querySelectorAll('.tab').forEach(el => {
        el.classList.remove('active');
    });

    document.getElementById(tab + '-tab').classList.add('active');

    document.querySelectorAll('.nav-btn').forEach(btn => {
        btn.classList.remove('active');
    });

    if (event && event.target) {
        event.target.classList.add('active');
    }
}

function handleFileSelect(event) {
    const file = event.target.files[0];

    if (!file) {
        alert("file kosong");
        return;
    }

    const reader = new FileReader();

    reader.onload = function(e) {
        currentImage = e.target.result;

        const img = document.getElementById('preview-image');
        img.src = currentImage;
        img.style.display = "block";
    };

    reader.readAsDataURL(file);
}

async function analyzeImage() {
    const resultBox = document.getElementById('result');

    if (!currentImage) {
        alert("upload dulu gambarnya");
        return;
    }

    resultBox.innerText = "lagi cek...";

    try {
        const res = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ image: currentImage })
        });

        const data = await res.json();

        if (!data.success) {
            resultBox.innerText = "error: " + data.error;
            return;
        }

        showResult(data);

    } catch (e) {
        resultBox.innerText = "gagal, coba lagi";
    }
}

function showResult(data) {
    const box = document.getElementById('result');

    const isAI = data.prediction === "AI";

    let txt = "";

    if (isAI) {
        txt = "AI (" + data.confidence + "%)";
    } else {
        txt = "Human (" + data.confidence + "%)";
    }

    txt += "\nAI: " + data.raw_prob_ai + "% | Human: " + data.raw_prob_human + "%";

    box.innerText = txt;
}

async function updateStats() {
    try {
        const res = await fetch('/api/stats');
        const data = await res.json();

        if (data.success) {
            console.log(data.total);
        }
    } catch (e) {}
}

document.addEventListener('DOMContentLoaded', function() {
    const firstBtn = document.querySelector('.nav-btn');
    if (firstBtn) firstBtn.classList.add('active');

    updateStats();
});