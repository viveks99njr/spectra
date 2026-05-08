const API_URL = 'http://localhost:8000/api';

// --- Authentication UI Logic ---
document.addEventListener('DOMContentLoaded', () => {
    // Login
    const loginForm = document.getElementById('login-form');
    if (loginForm) {
        loginForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const u = document.getElementById('username').value;
            const p = document.getElementById('password').value;
            const err = document.getElementById('login-error');
            try {
                const res = await fetch(`${API_URL}/login`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ username: u, password: p })
                });
                if (!res.ok) throw new Error("Invalid username or password");
                const data = await res.json();
                localStorage.setItem('userId', data.id);
                localStorage.setItem('username', data.username);
                window.location.href = '/dashboard.html';
            } catch (e) {
                err.textContent = e.message;
                err.style.display = 'block';
            }
        });
    }

    // Register
    const regForm = document.getElementById('register-form');
    if (regForm) {
        regForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const u = document.getElementById('reg-username').value;
            const p = document.getElementById('reg-password').value;
            const err = document.getElementById('reg-error');
            try {
                const res = await fetch(`${API_URL}/register`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ username: u, password: p })
                });
                if (!res.ok) throw new Error("Username already exists");
                const data = await res.json();
                localStorage.setItem('userId', data.id);
                localStorage.setItem('username', data.username);
                window.location.href = '/dashboard.html';
            } catch (e) {
                err.textContent = e.message;
                err.style.display = 'block';
            }
        });
    }

    // Logout
    const logoutBtn = document.getElementById('logout-btn');
    if (logoutBtn) {
        logoutBtn.addEventListener('click', () => {
            localStorage.clear();
            window.location.href = '/index.html';
        });
    }
});

function requireAuth() {
    if (!localStorage.getItem('userId')) {
        window.location.href = '/index.html';
    } else {
        const msg = document.getElementById('welcome-msg');
        if (msg) msg.textContent = `Welcome back, Dr. ${localStorage.getItem('username')}`;
    }
}

// --- Dashboard Logic ---
async function loadDashboard() {
    const userId = localStorage.getItem('userId');
    try {
        const res = await fetch(`${API_URL}/users/${userId}/dashboard`);
        const data = await res.json();
        
        // Stats
        document.getElementById('stat-total').textContent = data.stats.total;
        document.getElementById('stat-high').textContent = data.stats.high;
        document.getElementById('stat-mod').textContent = data.stats.moderate;
        document.getElementById('stat-low').textContent = data.stats.low;
        
        // Table
        const tbody = document.getElementById('recent-screenings-body');
        tbody.innerHTML = '';
        if (data.recent_screenings.length === 0) {
            tbody.innerHTML = '<tr><td colspan="6" class="text-center">No screenings found.</td></tr>';
            return;
        }
        
        data.recent_screenings.forEach(s => {
            const riskClass = s.risk_level === 'HIGH' ? 'badge-danger' : (s.risk_level === 'MODERATE' ? 'badge-warning' : 'badge-success');
            const d = new Date(s.timestamp).toLocaleDateString();
            tbody.innerHTML += `
                <tr>
                    <td>${d}</td>
                    <td style="font-weight:600">${s.first_name} ${s.last_name}</td>
                    <td><span class="badge ${riskClass}">${s.risk_level}</span></td>
                    <td>${Number(s.confidence || 0).toFixed(1)}%</td>
                    <td class="text-secondary">${s.observer}</td>
                    <td><a href="/students.html?id=${s.student_id}" class="btn btn-secondary" style="padding:0.25rem 0.5rem; font-size:0.75rem;">View</a></td>
                </tr>
            `;
        });
    } catch (e) {
        console.error("Failed to load dashboard", e);
    }
}

// --- Students Logic ---
async function loadStudents() {
    const userId = localStorage.getItem('userId');
    try {
        const res = await fetch(`${API_URL}/users/${userId}/students`);
        const data = await res.json();
        const tbody = document.getElementById('students-body');
        tbody.innerHTML = '';
        if (data.length === 0) {
            tbody.innerHTML = '<tr><td colspan="5" class="text-center">No students registered yet.</td></tr>';
        } else {
            data.forEach(s => {
                const sexStr = s.sex === 1 ? 'M' : 'F';
                const d = new Date(s.created_at).toLocaleDateString();
                tbody.innerHTML += `
                    <tr>
                        <td class="text-secondary">#${s.id}</td>
                        <td style="font-weight:600">${s.first_name} ${s.last_name}</td>
                        <td>${s.age} yrs / ${sexStr}</td>
                        <td class="text-secondary">${d}</td>
                        <td>
                            <button onclick="viewStudentDetails(${s.id})" class="btn btn-secondary" style="padding:0.25rem 0.5rem; font-size:0.75rem;">Profile</button>
                            <a href="/screening.html?sid=${s.id}" class="btn btn-primary" style="padding:0.25rem 0.5rem; font-size:0.75rem; border-radius:4px;"><i data-lucide="play-circle" style="width:14px; height:14px;"></i> Screen</a>
                        </td>
                    </tr>
                `;
            });
            lucide.createIcons(); // refresh dynamically added icons
        }

        // Auto open if ID in URL
        const params = new URLSearchParams(window.location.search);
        if (params.get('id')) {
            viewStudentDetails(params.get('id'));
        }
    } catch (e) {
        console.error("Failed to load students", e);
    }
}

async function createStudent(e) {
    e.preventDefault();
    const payload = {
        user_id: parseInt(localStorage.getItem('userId')),
        first_name: document.getElementById('fname').value,
        last_name: document.getElementById('lname').value,
        age: parseInt(document.getElementById('age').value),
        sex: parseInt(document.getElementById('sex').value),
        jaundice: parseInt(document.getElementById('jaundice').value),
        family_history: parseInt(document.getElementById('family').value)
    };
    try {
        await fetch(`${API_URL}/students`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(payload)
        });
        document.getElementById('add-student-panel').style.display = 'none';
        document.getElementById('student-form').reset();
        loadStudents();
    } catch (e) {
        alert("Failed to create student.");
    }
}

async function viewStudentDetails(studentId) {
    try {
        const res = await fetch(`${API_URL}/students/${studentId}`);
        const student = await res.json();
        
        document.getElementById('modal-student-name').textContent = `${student.first_name} ${student.last_name}`;
        document.getElementById('modal-student-info').innerHTML = `
            Age: <strong>${student.age}</strong> &bull; Sex: <strong>${student.sex === 1 ? 'Male' : 'Female'}</strong><br/>
            Jaundice: ${student.jaundice ? 'Yes' : 'No'} &bull; Family History: ${student.family_history ? 'Yes' : 'No'}<br/>
            Registered: ${new Date(student.created_at).toLocaleDateString()}
        `;
        document.getElementById('run-screening-btn').href = `/screening.html?sid=${studentId}`;
        
        // Load history
        const hRes = await fetch(`${API_URL}/students/${studentId}/screenings`);
        const history = await hRes.json();
        
        const canvas = document.getElementById('historyChart');
        if (canvas) {
            const ctx = canvas.getContext('2d');
            if (window.historyChartInstance) window.historyChartInstance.destroy();
            
            if (history.length > 1) {
                const labels = history.slice().reverse().map(h => new Date(h.timestamp).toLocaleDateString());
                const dataPts = history.slice().reverse().map(h => h.risk_percent);
                window.historyChartInstance = new Chart(ctx, {
                    type: 'line',
                    data: {
                        labels: labels,
                        datasets: [{
                            label: 'Risk %',
                            data: dataPts,
                            borderColor: 'rgba(59, 130, 246, 1)',
                            backgroundColor: 'rgba(59, 130, 246, 0.1)',
                            borderWidth: 2,
                            fill: true,
                            tension: 0.3
                        }]
                    },
                    options: { responsive: true, scales: { y: { beginAtZero: true, max: 100 } } }
                });
                canvas.style.display = 'block';
            } else {
                canvas.style.display = 'none';
            }
        }
        
        const hc = document.getElementById('history-container');
        if (history.length === 0) {
            hc.innerHTML = '<p class="text-secondary" style="background:rgba(0,0,0,0.05); padding:1rem; border-radius:8px;">No screenings on record.</p>';
        } else {
            hc.innerHTML = '';
            history.forEach((h, i) => {
                const color = h.risk_level === 'HIGH' ? 'var(--danger)' : (h.risk_level === 'MODERATE' ? 'var(--warning)' : 'var(--success)');
                hc.innerHTML += `
                    <div class="mb-2" style="background:rgba(0,0,0,0.03); padding:1rem; border-radius:8px; border-left:4px solid ${color}">
                        <div class="flex justify-between align-center mb-1">
                            <h4 style="margin:0">${new Date(h.timestamp).toLocaleString()}</h4>
                            <span class="badge" style="background:${color}; color:#fff">${h.risk_level} (${h.risk_percent.toFixed(1)}%)</span>
                        </div>
                        <p class="text-secondary" style="font-size:0.875rem; margin-bottom:0.5rem">Observer: ${h.observer} &bull; Est. Uncertainty: ${Number(h.confidence || 0).toFixed(1)}%</p>
                        ${i===0 ? `<p style="font-size:0.75rem; color:var(--accent-primary)"><i data-lucide="info" style="width:12px;height:12px;vertical-align:-2px"></i> Latest Report | Next due: ${h.next_screening_date}</p>` : ''}
                    </div>
                `;
            });
            lucide.createIcons();
        }
        
        document.getElementById('student-details-modal').style.display = 'block';
        document.getElementById('modal-backdrop').style.display = 'block';
    } catch(e) {
        alert("Failed to load student details");
    }
}

// --- Screening Wizard Logic ---
const AQ10_QUESTIONS = [
    {id:"A1", t:"Does the child notice small sounds others do not?"},
    {id:"A2", t:"Does the child miss important details or become overly focused on one part of a task?"},
    {id:"A3", t:"Does the child struggle to manage multiple conversations in a group?"},
    {id:"A4", t:"Does the child struggle to do more than one thing at once?"},
    {id:"A5", t:"Does the child struggle to understand jokes or sarcasm?"},
    {id:"A6", t:"Does the child avoid or struggle with casual social chit-chat?"},
    {id:"A7", t:"Does the child struggle to imagine story characters or pretend-play situations?"},
    {id:"A8", t:"Does the child find it difficult to make new friends?"},
    {id:"A9", t:"Does the child constantly notice patterns in things?"},
    {id:"A10",t:"Does the child struggle to understand others' intentions?"}
];

const RISK_FOLLOWUP = {
    HIGH: [
        {id:"eye_contact", t:"Avoids eye contact consistently?"},
        {id:"name_response", t:"Fails to respond to their own name?"},
        {id:"repetitive_motion", t:"Repetitive body movements observed?"},
        {id:"meltdowns", t:"Frequent emotional meltdowns over small changes?"}
    ],
    MODERATE: [
        {id:"social_avoidance", t:"Occasional social avoidance or withdrawal?"},
        {id:"communication_delay", t:"Noticeable communication or speech delay?"},
        {id:"sensory_sensitivity", t:"Unusual sensitivity to light/sound/textures?"}
    ],
    LOW: [
        {id:"behavior_change", t:"Any recent or sudden changes in behaviour?"},
        {id:"regression", t:"Has the child lost any previously mastered skills?"}
    ]
};

let currentStudentId = null;
let currentPrediction = null; // intermediate AI suggestion

async function initScreeningWizard() {
    const params = new URLSearchParams(window.location.search);
    currentStudentId = params.get('sid');
    if (!currentStudentId) window.location.href = '/students.html';
    
    // Load student title
    try {
        const res = await fetch(`${API_URL}/students/${currentStudentId}`);
        const data = await res.json();
        document.getElementById('screening-student-info').textContent = `Evaluating: ${data.first_name} ${data.last_name} (${data.age} yrs)`;
    } catch (e) {}

    // Build AQ10 HTML
    const aq10Div = document.getElementById('aq10-questions');
    if(!aq10Div) return;
    AQ10_QUESTIONS.forEach((q, idx) => {
        aq10Div.innerHTML += `
            <div class="form-group" style="background:rgba(0,0,0,0.03); padding:1rem; border-radius:8px; border-left:3px solid var(--accent-secondary)">
                <label class="form-label text-primary" style="font-size:1rem;">${idx+1}. ${q.t}</label>
                <p class="text-secondary" style="font-size:0.8rem; margin:0.25rem 0 0;">Answer "Yes" only when this concern is present.</p>
                <div class="flex gap-4" style="margin-top:0.5rem;">
                    <label style="cursor:pointer; display:flex; align-items:center; gap:0.5rem;"><input type="radio" name="${q.id}" value="1"> Yes</label>
                    <label style="cursor:pointer; display:flex; align-items:center; gap:0.5rem;"><input type="radio" name="${q.id}" value="0"> No</label>
                </div>
            </div>
        `;
    });
}

function nextStep(stepId) {
    document.querySelectorAll('.step-container').forEach(el => el.classList.remove('active'));
    document.getElementById(stepId).classList.add('active');
    updateProgress(stepId);
}

function prevStep(stepId) {
    document.getElementById('error-alert').style.display='none';
    nextStep(stepId);
}

function updateProgress(stepId) {
    const pBar = document.getElementById('screening-progress');
    if (stepId === 'step-observer') pBar.style.width = '20%';
    if (stepId === 'step-core') pBar.style.width = '40%';
    if (stepId === 'step-adaptive') pBar.style.width = '60%';
    if (stepId === 'step-protocol') pBar.style.width = '80%';
    if (stepId === 'step-result') pBar.style.width = '100%';
}

async function submitCoreAndGetAdaptive() {
    document.getElementById('error-alert').style.display='none';
    const answers = [];
    let complete = true;
    AQ10_QUESTIONS.forEach(q => {
        const val = document.querySelector(`input[name="${q.id}"]:checked`);
        if (val) answers.push(parseInt(val.value));
        else complete = false;
    });

    if(!complete) {
        document.getElementById('error-alert').style.display='block';
        return;
    }

    // Call API for intermediate prediction to get SHAP & Adaptive Questions
    const btn = document.querySelector('#step-core .btn-primary');
    btn.innerHTML = `<i data-lucide="loader-2" class="spin"></i> Processing...`;
    lucide.createIcons();

    try {
        const res = await fetch(`${API_URL}/screenings/predict`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ 
                student_id: parseInt(currentStudentId),
                answers: answers 
            })
        });
        
        let resData;
        const text = await res.text();
        try {
            resData = JSON.parse(text);
        } catch(e) {
            throw new Error(`Server returned invalid response: ${text.substring(0,50)}...`);
        }
        
        if (!res.ok) throw new Error(resData.detail || "Prediction modeling failed");
        currentPrediction = resData;
        
        // Build Adaptive Step — SHAP preview bars
        const adDiv = document.getElementById('adaptive-questions');
        adDiv.innerHTML = '';
        
        // Use enriched shap_explanation if available, fall back to shap_pairs
        const shapData = currentPrediction.shap_explanation || currentPrediction.shap_pairs || [];

        let shapBars = '';
        shapData.slice(0, 6).forEach((p) => {
            const feat  = p.feature || p.feature;
            const value = p.value !== undefined ? p.value : 0;
            const label = p.label || feat;
            const dir   = p.direction || (value >= 0 ? 'increases' : 'decreases');
            const pct   = p.pct_contribution || Math.min(Math.abs(value) * 100, 100);
            const barColor = dir === 'increases' ? '#E05252' : '#5294E0';
            const icon     = dir === 'increases' ? '▲' : '▼';
            shapBars += `
                <div class="shap-bar-container" style="margin-bottom:0.6rem;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:3px;">
                        <span class="shap-label" style="font-size:0.8rem; font-weight:600;">${label}</span>
                        <span style="font-size:0.75rem; color:${barColor};">${icon} ${dir} risk &bull; ${pct.toFixed(1)}%</span>
                    </div>
                    <div class="shap-track" style="background:rgba(0,0,0,0.08); border-radius:4px; height:10px;">
                        <div style="width:${Math.min(pct, 100)}%; background:${barColor}; border-radius:4px; height:10px; transition:width 0.4s;"></div>
                    </div>
                </div>
            `;
        });

        const shapPreview = document.getElementById('shap-preview');
        if(shapBars && shapData.length > 0) {
            document.getElementById('shap-bars').innerHTML = shapBars;
            if (shapPreview) shapPreview.style.display = 'block';
        } else {
            if (shapPreview) shapPreview.style.display = 'none';
        }

        const adaptiveQ = currentPrediction.adaptive_questions;
        if(Object.keys(adaptiveQ).length === 0 || currentPrediction.shap_top_features.length === 0) {
            adDiv.innerHTML = '<p class="text-secondary">No targeted follow-ups required based on current markers.</p>';
        } else {
            let acount = 1;
            for (const [feat, questions] of Object.entries(adaptiveQ)) {
                questions.forEach((qtext, qidx) => {
                    const qId = `adapt_${feat}_${qidx}`;
                    adDiv.innerHTML += `
                        <div class="form-group">
                            <label class="form-label">${acount++}. ${qtext}</label>
                            <div class="flex gap-4">
                                <label><input type="radio" name="${qId}" value="1"> Yes</label>
                                <label><input type="radio" name="${qId}" value="0"> No</label>
                            </div>
                        </div>
                    `;
                });
            }
        }

        nextStep('step-adaptive');
    } catch(e) {
        alert("Inference failed: " + e.message);
    } finally {
        btn.innerHTML = `Process Inference <i data-lucide="cpu"></i>`;
        lucide.createIcons();
    }
}

function submitAdaptiveAndGetFollowup() {
    document.getElementById('error-alert').style.display='none';
    const adDiv = document.getElementById('adaptive-questions');
    let complete = true;
    adDiv.querySelectorAll('input[type="radio"]').forEach(r => {
        if(!document.querySelector(`input[name="${r.name}"]:checked`)) complete = false;
    });

    if(!complete && adDiv.innerHTML.includes('input')) {
        document.getElementById('error-alert').style.display='block';
        return;
    }

    // Prepare Risk Protocol
    const risk = currentPrediction.risk_level;
    const pdiv = document.getElementById('protocol-questions');
    pdiv.innerHTML = `<div class="badge ${risk==='HIGH'?'badge-danger':(risk==='MODERATE'?'badge-warning':'badge-success')} mb-4" style="font-size:1rem; padding:0.5rem 1rem;">Protocol: ${risk} LEVEL</div>`;
    
    RISK_FOLLOWUP[risk].forEach((q, idx) => {
        pdiv.innerHTML += `
            <div class="form-group">
                <label class="form-label">${idx+1}. ${q.t}</label>
                <div class="flex gap-4">
                    <label><input type="radio" name="prot_${q.id}" value="1"> Yes</label>
                    <label><input type="radio" name="prot_${q.id}" value="0"> No</label>
                </div>
            </div>
        `;
    });
    
    nextStep('step-protocol');
}

// ─────────────────────────────────────────────────────────────────────────────
// SHAP Explanation Panel renderer
// Called after a final prediction is received to populate the result screen
// ─────────────────────────────────────────────────────────────────────────────
function renderShapExplanation(pred) {
    const container = document.getElementById('shap-explanation-panel');
    const reasonText = document.getElementById('result-reason-text');
    const recContainer = document.getElementById('result-recommendations-panel');
    if (!container) return;

    const shapData = pred.shap_explanation || pred.shap_pairs || [];
    if (!shapData || shapData.length === 0) {
        container.style.display = 'none';
        if (recContainer) recContainer.style.display = 'none';
        if (reasonText) {
            reasonText.textContent = 'No feature-level reason summary is available for this result.';
        }
        return;
    }

    // Separate risk-increasing vs. risk-decreasing features
    const increasing = shapData.filter(p => (p.direction || (p.value >= 0 ? 'increases' : 'decreases')) === 'increases').slice(0, 5);
    const decreasing = shapData.filter(p => (p.direction || (p.value >= 0 ? 'increases' : 'decreases')) === 'decreases').slice(0, 3);

    let html = `
        <div style="margin-top:1.5rem; padding:1.25rem; background:rgba(0,0,0,0.04); border-radius:12px;">
            <h4 style="margin:0 0 0.25rem 0; display:flex; align-items:center; gap:0.5rem;">
                <i data-lucide="bar-chart-2" style="width:18px; height:18px; color:var(--accent-primary);"></i>
                Why this result? — Feature Contributions (SHAP)
            </h4>
            <p style="font-size:0.8rem; color:var(--text-secondary); margin:0 0 1rem 0;">
                Each bar shows how much a specific behaviour pushed the risk score up (red) or down (blue). 
                Wider bar = stronger influence. These are not a diagnosis — they highlight areas for clinical attention.
            </p>
    `;

    if (increasing.length > 0) {
        html += `<p style="font-size:0.8rem; font-weight:700; margin-bottom:0.5rem; color:#E05252;">▲ Factors that increased risk</p>`;
        increasing.forEach(p => {
            const label = p.label || p.feature;
            const pct   = p.pct_contribution !== undefined ? p.pct_contribution : Math.min(Math.abs(p.value) * 100, 100);
            const strength = p.strength || 'moderate';
            const strengthColor = strength === 'strong' ? '#E05252' : (strength === 'moderate' ? '#E0A252' : '#888');
            html += `
                <div style="margin-bottom:0.85rem; padding:0.85rem; background:rgba(224,82,82,0.06); border-radius:10px; border-left:3px solid #E05252;">
                    <div style="display:flex; justify-content:space-between; margin-bottom:3px;">
                        <span style="font-size:0.82rem; font-weight:600;">${label}</span>
                        <span style="font-size:0.75rem; color:${strengthColor}; font-weight:600;">${strength.toUpperCase()} · ${pct.toFixed(1)}% of signal</span>
                    </div>
                    <p style="margin:0 0 0.45rem 0; font-size:0.8rem; color:var(--text-secondary);">${p.cause_text || `${label} influenced the final score.`}</p>
                    <div style="background:rgba(0,0,0,0.08); border-radius:6px; height:12px; overflow:hidden;">
                        <div style="width:${Math.min(pct, 100)}%; background:linear-gradient(90deg,#E05252,#c43b3b); border-radius:6px; height:12px; transition:width 0.5s;"></div>
                    </div>
                </div>
            `;
        });
    }

    if (decreasing.length > 0) {
        html += `<p style="font-size:0.8rem; font-weight:700; margin:1rem 0 0.5rem 0; color:#5294E0;">▼ Factors that decreased risk</p>`;
        decreasing.forEach(p => {
            const label = p.label || p.feature;
            const pct   = p.pct_contribution !== undefined ? p.pct_contribution : Math.min(Math.abs(p.value) * 100, 100);
            html += `
                <div style="margin-bottom:0.85rem; padding:0.85rem; background:rgba(82,148,224,0.06); border-radius:10px; border-left:3px solid #5294E0;">
                    <div style="display:flex; justify-content:space-between; margin-bottom:3px;">
                        <span style="font-size:0.82rem; font-weight:600;">${label}</span>
                        <span style="font-size:0.75rem; color:#5294E0; font-weight:600;">${pct.toFixed(1)}% of signal</span>
                    </div>
                    <p style="margin:0 0 0.45rem 0; font-size:0.8rem; color:var(--text-secondary);">${p.cause_text || `${label} influenced the final score.`}</p>
                    <div style="background:rgba(0,0,0,0.08); border-radius:6px; height:12px; overflow:hidden;">
                        <div style="width:${Math.min(pct, 100)}%; background:linear-gradient(90deg,#5294E0,#3a6fc4); border-radius:6px; height:12px; transition:width 0.5s;"></div>
                    </div>
                </div>
            `;
        });
    }

    // Plain-language reasons if available
    if (pred.shap_reasons && pred.shap_reasons.length > 0) {
        if (reasonText) {
            reasonText.textContent = pred.shap_reasons.join(' ');
        }
        html += `
            <div style="margin-top:1rem; padding:0.75rem; background:rgba(0,0,0,0.04); border-radius:8px; border-left:3px solid var(--accent-primary);">
                <p style="font-size:0.8rem; font-weight:700; margin:0 0 0.4rem 0;">Summary</p>
                <ul style="margin:0; padding-left:1.2rem; font-size:0.82rem; color:var(--text-secondary);">
                    ${pred.shap_reasons.map(r => `<li style="margin-bottom:0.25rem;">${r}</li>`).join('')}
                </ul>
            </div>
        `;
    } else if (reasonText) {
        const strongest = increasing.slice(0, 3).map(p => p.label || p.feature);
        reasonText.textContent = strongest.length > 0
            ? `This result was driven mainly by ${strongest.join(', ')}.`
            : 'The model produced a result, but no plain-language reason summary is available.';
    }

    html += `
        <p style="font-size:0.72rem; color:var(--text-secondary); margin-top:1rem; font-style:italic;">
            ⚠ This screening tool is an assistive aid only. Results must be interpreted by a qualified clinician. 
            SHAP values reflect model signal, not clinical certainty.
        </p>
    </div>`;

    container.innerHTML = html;
    container.style.display = 'block';
    if (recContainer) {
        const recommendations = pred.recommendations || increasing.slice(0, 3).map(p => p.recommendation).filter(Boolean);
        if (recommendations.length > 0) {
            recContainer.innerHTML = `
                <div style="padding:1.1rem 1.25rem; background:rgba(37,99,235,0.06); border-radius:12px; border-left:4px solid var(--accent-primary);">
                    <h4 style="margin:0 0 0.75rem 0; color:var(--text-primary);">Recommended next steps</h4>
                    <ul style="margin:0; padding-left:1.2rem; color:var(--text-secondary); font-size:0.84rem;">
                        ${recommendations.map(r => `<li style="margin-bottom:0.45rem;">${r}</li>`).join('')}
                    </ul>
                </div>
            `;
            recContainer.style.display = 'block';
        } else {
            recContainer.style.display = 'none';
        }
    }
    lucide.createIcons();
}

async function finalizeScreening() {
    document.getElementById('error-alert').style.display='none';
    const pdiv = document.getElementById('protocol-questions');
    let complete = true;
    pdiv.querySelectorAll('input[type="radio"]').forEach(r => {
        if(!document.querySelector(`input[name="${r.name}"]:checked`)) complete = false;
    });

    if(!complete) {
        document.getElementById('error-alert').style.display='block';
        return;
    }

    nextStep('step-result');

    // Collect Data
    const answers = AQ10_QUESTIONS.map(q => parseInt(document.querySelector(`input[name="${q.id}"]:checked`).value));
    
    const adaptive_responses = {};
    for (const [feat, qlist] of Object.entries(currentPrediction.adaptive_questions)) {
        adaptive_responses[feat] = [];
        qlist.forEach((_, qidx) => {
            const val = document.querySelector(`input[name="adapt_${feat}_${qidx}"]:checked`);
            if (val) adaptive_responses[feat].push(parseInt(val.value));
        });
    }

    const followup = {};
    RISK_FOLLOWUP[currentPrediction.risk_level].forEach(q => {
        const val = document.querySelector(`input[name="prot_${q.id}"]:checked`);
        if(val) followup[q.id] = parseInt(val.value);
    });

    const payload = {
        student_id: parseInt(currentStudentId),
        observer: document.getElementById('observer-name').value,
        answers: answers,
        adaptive_responses: adaptive_responses,
        followup: followup
    };

    try {
        const res = await fetch(`${API_URL}/screenings`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(payload)
        });
        const finalData = await res.json();
        
        document.getElementById('loading-spinner').style.display = 'none';
        
        const finalPred = finalData.prediction;
        const resultCol = finalPred.risk_level === 'HIGH' ? 'var(--danger)' : (finalPred.risk_level === 'MODERATE' ? 'var(--warning)' : 'var(--success)');
        const icon = finalPred.risk_level === 'HIGH' ? 'alert-octagon' : (finalPred.risk_level === 'MODERATE' ? 'alert-triangle' : 'check-circle');
        
        // ── Core result display ──────────────────────────────────────────────
        document.getElementById('result-icon').setAttribute('data-lucide', icon);
        document.getElementById('result-icon').style.color = resultCol;
        document.getElementById('result-risk-level').style.color = resultCol;
        document.getElementById('result-risk-level').textContent = finalPred.risk_level + ' RISK';
        document.getElementById('result-prob').textContent = finalPred.risk_percent.toFixed(1) + '% ± ' + (finalPred.uncertainty_bounds_percent || 0.0).toFixed(1) + '%';
        document.getElementById('result-prob').style.color = resultCol;
        document.getElementById('result-conf').textContent = 'Â±' + (finalPred.uncertainty_bounds_percent || 0.0).toFixed(1) + '%';
        document.getElementById('result-date').textContent = finalPred.next_screening_date;
        
        // ── SHAP explanation panel (NEW) ────────────────────────────────────
        renderShapExplanation(finalPred);

        document.getElementById('result-content').style.display = 'block';
        lucide.createIcons();

    } catch(e) {
        document.getElementById('loading-spinner').innerHTML = `<p style="color:var(--danger)">Failed to save screening: ${e.message}</p>`;
    }
}
