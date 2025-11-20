// bird_predict.js - minimal drag/drop + file upload to /api/predict
console.log("bird_predict.js loaded");

const drop = document.getElementById('drop');
const fileInput = document.getElementById('fileInput');
const chooseBtn = document.getElementById('chooseBtn');
const filenameP = document.getElementById('filename');
const statusDiv = document.getElementById('status');
const resultSection = document.getElementById('result');
const resultTop = document.getElementById('resultTop');
const predictionsList = document.getElementById('predictionsList');
const debugPre = document.getElementById('debug');
const audioPlayer = document.getElementById('player');

// small spinner element (created once)
const spinner = document.createElement('span');
spinner.className = 'spinner';

// No confidence is shown — UI will display only the top bird name.

chooseBtn.addEventListener('click', (e) => {
  e.preventDefault();
  fileInput.click();
});

fileInput.addEventListener('change', (e) => {
  const f = e.target.files[0];
  if (f) handleFile(f);
});

// drag handlers
drop.addEventListener('dragover', (e) => {
  e.preventDefault();
  drop.classList.add('dragover');
});
drop.addEventListener('dragleave', (e) => {
  drop.classList.remove('dragover');
});
drop.addEventListener('drop', (e) => {
  e.preventDefault();
  drop.classList.remove('dragover');
  const f = e.dataTransfer.files && e.dataTransfer.files[0];
  if (f) handleFile(f);
});

function setStatus(s) {
  statusDiv.textContent = s;
}

function clearResults() {
  resultTop.textContent = '';
  if (predictionsList) {
    predictionsList.innerHTML = '';
    predictionsList.hidden = true;
  }
  debugPre.textContent = '';
  debugPre.hidden = true;
  resultSection.hidden = true;
}

function handleFile(file) {
  filenameP.textContent = `Selected: ${file.name}`;
  clearResults();

  // File type check
  if (!file.type.startsWith('audio/') && !file.name.match(/\.(mp3|wav|flac|m4a|ogg)$/i)) {
    setStatus('Please select an audio file (mp3, wav, m4a, ogg...)');
    return;
  }

  // set up audio player
  try {
    const audioURL = URL.createObjectURL(file);
    audioPlayer.src = audioURL;
    audioPlayer.style.display = 'block';
    audioPlayer.play().catch(() => {});
  } catch (err) {
    console.warn('audio player error', err);
  }

  uploadFile(file);
}

async function uploadFile(file) {
  setStatus('Uploading');
  statusDiv.appendChild(spinner);

  const fd = new FormData();
  fd.append('audio', file, file.name);

  try {
    const resp = await fetch('/api/predict', {
      method: 'POST',
      body: fd
    });

    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ error: 'server error' }));
      setStatus('Server error');
      showError('Prediction error: ' + (err.error || JSON.stringify(err)));
      console.error('server error', err);
      return;
    }

    const json = await resp.json();
    setStatus('Done');
    if (spinner.parentNode === statusDiv) statusDiv.removeChild(spinner);

    if (json.top) {
      renderResults(json);
    } else {
      showError('No prediction returned. Check server logs.');
      console.log(json);
    }

  } catch (err) {
    setStatus('Network error');
    if (spinner.parentNode === statusDiv) statusDiv.removeChild(spinner);
    showError('Network or fetch error: ' + err.message);
    console.error(err);
  }
}

function showError(msg) {
  resultTop.textContent = msg;
  resultTop.className = 'error';
  resultSection.hidden = false;
}

function renderResults(json) {
  resultTop.className = '';
  const top = json.top;
  // Show only the top label (no confidence number)
  resultTop.innerHTML = `<div class="top-only"><div class="top-label">${escapeHtml(top.label)}</div></div>`;
  if (predictionsList) predictionsList.hidden = true;

  // optional debug
  if (json.debug_stdout) {
    debugPre.textContent = json.debug_stdout.join('\n');
    debugPre.hidden = false;
  }

  resultSection.hidden = false;
}

function escapeHtml(s){
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}
