let currentProjectId = null;
let eventSource = null;

function showView(name) {
    document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
    document.getElementById('view-' + name).classList.add('active');
    if (name === 'projects') loadProjects();
    if (name === 'settings') loadProviders();
}

async function api(url, options = {}) {
    const resp = await fetch(url, options);
    if (!resp.ok) {
        const text = await resp.text();
        throw new Error(text);
    }
    return resp.json();
}

async function loadProjects() {
    const projects = await api('/api/projects');
    const container = document.getElementById('project-list');
    if (projects.length === 0) {
        container.innerHTML = '<p class="text-muted mt-2">暂无项目</p>';
        return;
    }
    container.innerHTML = projects.map(p => `
        <div class="card" style="cursor:pointer" onclick="openProject('${p.id}')">
            <div class="flex" style="justify-content:space-between">
                <strong>${p.name}</strong>
                <span class="text-muted">${p.stage}</span>
            </div>
            <div class="text-muted mt-2">
                ${p.total_chars ? p.total_chars + '字' : '未解析'} |
                改写进度: ${p.rewritten_chapters}/60
            </div>
        </div>
    `).join('');
}

document.getElementById('create-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const name = document.getElementById('project-name').value;
    const file = document.getElementById('project-file').files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append('name', name);
    formData.append('file', file);

    await fetch('/api/projects', { method: 'POST', body: formData });
    document.getElementById('create-form').reset();
    loadProjects();
});

const STAGES = [
    { key: 'parsing', label: '解析' },
    { key: 'summarizing', label: '摘要' },
    { key: 'synthesizing', label: '合成' },
    { key: 'outlining', label: '大纲' },
    { key: 'rewriting', label: '改写' },
    { key: 'merging', label: '合并' },
];

const STAGE_ORDER = ['created', 'parsing', 'summarizing', 'synthesizing', 'outlining', 'rewriting', 'merging', 'completed'];

async function openProject(id) {
    currentProjectId = id;
    showView('detail');

    const project = await api(`/api/projects/${id}`);
    document.getElementById('detail-title').textContent = project.name;
    document.getElementById('detail-status').textContent =
        `状态: ${project.stage} | ${project.stage_progress || ''}`;

    const currentIdx = STAGE_ORDER.indexOf(project.stage);
    document.getElementById('stage-bar').innerHTML = STAGES.map((s, i) => {
        const stageIdx = STAGE_ORDER.indexOf(s.key);
        let cls = '';
        if (project.stage === 'error') cls = 'error';
        else if (stageIdx < currentIdx) cls = 'completed';
        else if (stageIdx === currentIdx) cls = 'active';
        return `<div class="stage ${cls}">${s.label}</div>`;
    }).join('');

    const providers = await api('/api/providers');
    document.getElementById('provider-select').innerHTML =
        providers.map(p => `<option value="${p.id}">${p.name} (${p.model})</option>`).join('') ||
        '<option disabled>请先添加提供商</option>';

    await loadChapters(id);
    connectSSE(id);
}

async function loadChapters(id) {
    try {
        const chapters = await api(`/api/projects/${id}/chapters`);
        const container = document.getElementById('chapter-list');
        if (chapters.length === 0) {
            container.innerHTML = '<p class="text-muted">大纲尚未生成</p>';
            return;
        }
        container.innerHTML = chapters.map(ch => `
            <div class="chapter-item">
                <div class="flex" style="align-items:center;gap:8px;flex:1">
                    <span class="status ${ch.status}"></span>
                    <span>第${ch.chapter}章 ${ch.title}</span>
                </div>
                <div class="flex gap-2" style="align-items:center">
                    <span class="text-muted">${ch.preview ? ch.preview.substring(0, 40) + '...' : ''}</span>
                    ${ch.status === 'completed' ?
                        `<button class="btn btn-sm btn-primary" onclick="rewriteChapter(${ch.chapter})">重写</button>` :
                        ''}
                </div>
            </div>
        `).join('');
    } catch (e) {
        document.getElementById('chapter-list').innerHTML = '<p class="text-muted">暂无数据</p>';
    }
}

async function startProject() {
    const select = document.getElementById('provider-select');
    const providerId = select.value;
    if (!providerId) return alert('请先选择提供商');
    await api(`/api/projects/${currentProjectId}/start?provider_id=${providerId}`, { method: 'POST' });
}

async function rewriteChapter(num) {
    const select = document.getElementById('provider-select');
    const providerId = select.value;
    if (!providerId) return alert('请先选择提供商');
    await api(`/api/projects/${currentProjectId}/rewrite-chapter?chapter_number=${num}&provider_id=${providerId}`, { method: 'POST' });
    await loadChapters(currentProjectId);
}

async function downloadOutput() {
    window.open(`/api/projects/${currentProjectId}/output`, '_blank');
}

function connectSSE(projectId) {
    if (eventSource) eventSource.close();
    eventSource = new EventSource(`/api/projects/${projectId}/progress`);
    eventSource.addEventListener('progress', (e) => {
        const data = JSON.parse(e.data);
        document.getElementById('detail-status').textContent =
            `状态: ${data.stage} | ${data.message}`;
        openProject(projectId);
    });
    eventSource.onerror = () => {};
}

async function loadProviders() {
    const providers = await api('/api/providers');
    const container = document.getElementById('provider-list');
    if (providers.length === 0) {
        container.innerHTML = '<p class="text-muted">暂无提供商</p>';
        return;
    }
    container.innerHTML = providers.map(p => `
        <div class="provider-item">
            <div>
                <strong>${p.name}</strong>
                <span class="text-muted"> - ${p.model}</span>
                <div class="text-muted">${p.provider_type} | ${p.max_context_tokens} tokens</div>
            </div>
            <button class="btn btn-danger btn-sm" onclick="deleteProvider(${p.id})">删除</button>
        </div>
    `).join('');
}

function showAddProvider() {
    document.getElementById('modal-provider').classList.add('active');
}

function hideModal(id) {
    document.getElementById(id).classList.remove('active');
}

document.getElementById('provider-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    await api('/api/providers', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            name: document.getElementById('prov-name').value,
            provider_type: document.getElementById('prov-type').value,
            api_key: document.getElementById('prov-key').value,
            base_url: document.getElementById('prov-url').value,
            model: document.getElementById('prov-model').value,
            max_context_tokens: parseInt(document.getElementById('prov-tokens').value),
        }),
    });
    hideModal('modal-provider');
    document.getElementById('provider-form').reset();
    loadProviders();
});

async function deleteProvider(id) {
    if (!confirm('确认删除此提供商？')) return;
    await api(`/api/providers/${id}`, { method: 'DELETE' });
    loadProviders();
}

loadProjects();
