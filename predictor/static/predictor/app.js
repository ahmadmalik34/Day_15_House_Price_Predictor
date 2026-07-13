/* Regression Lab — predict form client. */
'use strict';

const $ = (s, r = document) => r.querySelector(s);

function getCookie(name) {
  const m = document.cookie.match('(^|;)\\s*' + name + '\\s*=\\s*([^;]+)');
  return m ? m.pop() : '';
}

const toastEl = $('#toast');
let toastTimer;
function toast(msg, kind = '') {
  if (!toastEl) return;
  toastEl.textContent = msg;
  toastEl.className = 'toast show ' + kind;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (toastEl.className = 'toast'), 2600);
}

const FEATURES = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms',
                  'Population', 'AveOccup', 'Latitude', 'Longitude'];

const form = $('#predictForm');
if (form) {
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const payload = {};
    for (const f of FEATURES) {
      const v = form.elements[f].value;
      if (v === '' || isNaN(Number(v))) { toast(`Enter a number for ${f}`, 'err'); return; }
      payload[f] = Number(v);
    }
    const out = $('#poValue'), foot = $('#poFoot');
    out.textContent = '…';
    try {
      const res = await fetch('/predict/', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-CSRFToken': getCookie('csrftoken') },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Prediction failed');
      out.textContent = '$' + Number(data.price).toLocaleString();
      foot.textContent = `≈ ${data.price_100k} × $100k · median block value`;
    } catch (err) {
      out.textContent = '—';
      foot.textContent = err.message;
      toast(err.message, 'err');
    }
  });
}
