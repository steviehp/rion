function escHtml(s){return (s==null?'':String(s)).replace(/[&<>"]/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c];});}

document.addEventListener('DOMContentLoaded', () => {
    // --- DOM ELEMENTS ---
    const employeeList = document.getElementById('employee-list');
    const employeeCount = document.getElementById('employee-count');
    const boardStateBadge = document.getElementById('board-state-badge');
    const totalTokensLabel = document.getElementById('total-tokens');
    const compactionRatioBadge = document.getElementById('compaction-ratio');

    // Desks
    const desks = {
        ceo: document.getElementById('desk-ceo'),
        cio: document.getElementById('desk-cio'),
        cto: document.getElementById('desk-cto'),
        cpo: document.getElementById('desk-cpo'),
        cro: document.getElementById('desk-cro'),
        cfo: document.getElementById('desk-cfo')
    };
    const statuses = {
        ceo: document.getElementById('status-ceo'),
        cio: document.getElementById('status-cio'),
        cto: document.getElementById('status-cto'),
        cpo: document.getElementById('status-cpo'),
        cro: document.getElementById('status-cro'),
        cfo: document.getElementById('status-cfo')
    };
    const consoles = {
        ceo: document.getElementById('console-ceo'),
        cio: document.getElementById('console-cio'),
        cto: document.getElementById('console-cto'),
        cpo: document.getElementById('console-cpo'),
        cro: document.getElementById('console-cro'),
        cfo: document.getElementById('console-cfo')
    };

    // Code Sandbox Viewer
    const activeFileName = document.getElementById('active-file-name');
    const compilationBadge = document.getElementById('compilation-badge');
    const codeContent = document.getElementById('code-content');

    // Compaction Monitor Segments
    const segCold = document.getElementById('seg-cold');
    const segWarm = document.getElementById('seg-warm');
    const segHot = document.getElementById('seg-hot');

    // Compaction Monitor Tabs
    const tabCold = document.getElementById('tab-cold');
    const tabWarm = document.getElementById('tab-warm');
    const tabHot = document.getElementById('tab-hot');
    const tabButtons = document.querySelectorAll('.tab-btn');

    // Execution Terminal & Input
    const terminalContainer = document.getElementById('terminal-container');
    const btnClearLogs = document.getElementById('btn-clear-logs');
    const promptForm = document.getElementById('prompt-form');
    const promptInput = document.getElementById('prompt-input');
    const btnSubmit = document.getElementById('btn-submit');
    const btnText = btnSubmit.querySelector('.btn-text');
    const btnSpinner = btnSubmit.querySelector('.btn-spinner');

    // --- STATE VARIABLES ---
    let isExecuting = false;
    let pollIntervalId = null;
    let localTerminalLogs = [];

    // --- HELPERS ---
    function countWords(str) {
        if (!str) return 0;
        return str.trim().split(/\s+/).filter(w => w.length > 0).length;
    }

    function estimateTokens(str) {
        // Simple heuristic: 1 word ~ 1.33 tokens
        return Math.ceil(countWords(str) * 1.33);
    }

    function appendTerminalLine(text, type = 'system') {
        const line = document.createElement('div');
        line.className = `terminal-line ${type}-line`;
        line.textContent = text;
        terminalContainer.appendChild(line);
        terminalContainer.scrollTop = terminalContainer.scrollHeight;

        // Prevent overflow of UI logs memory
        if (terminalContainer.children.length > 200) {
            terminalContainer.removeChild(terminalContainer.firstChild);
        }
    }

    // --- TABS SYSTEM ---
    tabButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            tabButtons.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');

            const targetTab = btn.getAttribute('data-tab');
            [tabCold, tabWarm, tabHot].forEach(el => el.classList.remove('active'));

            document.getElementById(targetTab).classList.add('active');
        });
    });

    btnClearLogs.addEventListener('click', () => {
        terminalContainer.innerHTML = '';
        appendTerminalLine('[SYSTEM] Logs cleared.', 'system');
    });

    // --- RENDER DYNAMIC UI COMPONENT STATES ---
    function updateDesksUI(boardState, ctoDeliverables, ceoVerifications) {
        // Reset desk card states
        Object.keys(desks).forEach(role => {
            desks[role].classList.remove('active', 'failed');
            statuses[role].textContent = 'IDLE';
        });

        // Reset default console messages to prevent stale data
        consoles.ceo.textContent = 'CEO stands ready.';
        consoles.cio.textContent = 'CIO idle. Ready to retrieve.';
        consoles.cto.textContent = 'CTO awaiting specifications.';
        consoles.cpo.textContent = 'CPO idle. Ready to write.';

        // Set state badge
        boardStateBadge.textContent = boardState;

        // Remove badge classes and apply matching state color
        boardStateBadge.className = 'badge';
        if (boardState === 'COMPLETED') {
            boardStateBadge.classList.add('green-badge');
        } else if (boardState === 'INIT' || boardState === 'IDLE') {
            boardStateBadge.classList.add('blue-badge');
        } else if (boardState.includes('FAIL') || boardState.includes('ERROR')) {
            boardStateBadge.classList.add('red-badge');
        } else {
            boardStateBadge.classList.add('yellow-badge');
        }

        // Active role parsing from board state
        if (boardState === 'MEM_RETRIEVAL') {
            desks.cio.classList.add('active');
            statuses.cio.textContent = 'RETRIEVING';
            consoles.cio.textContent = 'CIO: Extracting variables from request...';
        } else if (boardState.startsWith('DEVELOPMENT') || boardState === 'CTO_CORRECTION') {
            desks.cto.classList.add('active');
            statuses.cto.textContent = boardState === 'CTO_CORRECTION' ? 'CORRECTING' : 'CODING';
            consoles.cto.textContent = 'CTO: Generating python script in sandbox...';
        } else if (boardState.startsWith('VERIFICATION')) {
            desks.ceo.classList.add('active');
            statuses.ceo.textContent = 'CHECKING';
            consoles.ceo.textContent = 'CEO: Evaluating Layer A compilation and run check...';
        } else if (boardState === 'DOCUMENTATION') {
            desks.cpo.classList.add('active');
            statuses.cpo.textContent = 'WRITING';
            consoles.cpo.textContent = 'CPO: Drafting final user notes...';
        } else if (boardState === 'COMPLETED') {
            statuses.ceo.textContent = 'IDLE';
            statuses.cio.textContent = 'IDLE';
            statuses.cto.textContent = 'IDLE';
            statuses.cpo.textContent = 'COMPLETE';
            consoles.cpo.textContent = 'CPO: Documentation posted. Task completed!';
        }

        // Apply failed badges if checks failed
        if (ceoVerifications && ceoVerifications.layer_a_checks.includes('FAILED_SYNTAX') && ctoDeliverables && !ctoDeliverables.compile_success) {
            desks.cto.classList.add('failed');
            statuses.cto.textContent = 'COMPILATION ERROR';
        }
    }

    // CRO (research) + CFO (per-query token usage) — ambient info desks, rendered
    // after updateDesksUI (which resets their status to IDLE each poll).
    function updateExecDesks(data) {
        // CFO: output tokens for the MOST RECENT model query only (replaced each
        // query, not cumulative).
        if (consoles.cfo && statuses.cfo) {
            const t = data.cfo_last_output_tokens;
            if (t === null || t === undefined) {
                statuses.cfo.textContent = 'IDLE';
                consoles.cfo.textContent = 'No queries yet.';
            } else {
                statuses.cfo.textContent = t + ' TOK';
                consoles.cfo.textContent = 'Last query output: ' + t + ' tokens';
            }
        }
        // CRO: knowledge base size (real vault stats from the backend).
        if (consoles.cro && statuses.cro) {
            const m = data.cro_metrics || {};
            if (m.knowledge_docs === undefined) {
                statuses.cro.textContent = 'IDLE';
                consoles.cro.textContent = 'CRO idle. Standing by.';
            } else {
                statuses.cro.textContent = 'READY';
                consoles.cro.textContent = m.knowledge_docs + ' knowledge docs · ' + (m.specialists || 0) + ' specialists';
            }
        }
    }

    function updateCompactionUI(chronicle) {
        if (!chronicle) return;

        const coldText = chronicle.cold_backstory || '';
        const warmText = chronicle.warm_chronicle || '';

        let hotText = '';
        let hotTokens = 0;
        if (chronicle.hot_turns && chronicle.hot_turns.length > 0) {
            chronicle.hot_turns.forEach(turn => {
                hotText += `${turn.role.toUpperCase()}: ${turn.text}\n\n`;
                hotTokens += estimateTokens(turn.text);
            });
        }

        // Estimate tokens
        const coldTokens = estimateTokens(coldText);
        const warmTokens = estimateTokens(warmText);

        const totalActiveTokens = coldTokens + warmTokens + hotTokens;

        // Calculate raw size (simulating raw uncompacted text)
        // If we didn't compact, all turns would be verbatim (hot)
        // Let's assume uncompacted context is roughly twice the active context if cold backstory has content
        const rawTokens = totalActiveTokens + (coldText ? Math.ceil(coldTokens * 2.5) : 0);
        const savings = rawTokens > totalActiveTokens ? Math.round(((rawTokens - totalActiveTokens) / rawTokens) * 100) : 0;

        // Render values
        totalTokensLabel.textContent = `${totalActiveTokens} / 2048 tokens`;
        compactionRatioBadge.textContent = `${savings}% savings`;
        compactionRatioBadge.className = savings > 0 ? 'badge green-badge' : 'badge blue-badge';

        // Update progress bar segment widths
        if (totalActiveTokens > 0) {
            segCold.style.width = `${(coldTokens / totalActiveTokens) * 100}%`;
            segWarm.style.width = `${(warmTokens / totalActiveTokens) * 100}%`;
            segHot.style.width = `${(hotTokens / totalActiveTokens) * 100}%`;
        } else {
            segCold.style.width = '0%';
            segWarm.style.width = '0%';
            segHot.style.width = '0%';
        }

        // Render tab contents
        tabCold.innerHTML = coldText ? `<div class="chronicle-paragraph">${coldText}</div>` : `<div class="empty-state">Cold backstory is empty. Content compacts here after multiple turns.</div>`;
        tabWarm.innerHTML = warmText ? `<div class="chronicle-paragraph">${warmText}</div>` : `<div class="empty-state">Warm chronicle is empty.</div>`;

        if (chronicle.hot_turns && chronicle.hot_turns.length > 0) {
            tabHot.innerHTML = chronicle.hot_turns.map(turn => `
                <div class="chronicle-item">
                    <div class="chronicle-role ${turn.role}">${turn.role}</div>
                    <div class="chronicle-text">${turn.text}</div>
                </div>
            `).join('');
        } else {
            tabHot.innerHTML = `<div class="empty-state">No recent hot verbatim turns.</div>`;
        }
    }

    function renderCodeSandboxViewer(ctoDeliverables, ceoVerifications) {
        if (!ctoDeliverables || !ctoDeliverables.source_code_path) {
            activeFileName.textContent = 'sandbox_output.py';
            compilationBadge.textContent = 'NO CODE';
            compilationBadge.className = 'file-badge';
            codeContent.textContent = '# No active code file generated in this session.\n# Run a C-Suite prompt below to watch the CTO write code.';
            return;
        }

        const pathParts = ctoDeliverables.source_code_path.split('\\');
        activeFileName.textContent = pathParts[pathParts.length - 1];

        // Compilation status
        if (ctoDeliverables.compile_success) {
            compilationBadge.textContent = 'PASSED';
            compilationBadge.className = 'file-badge passed';
        } else if (ceoVerifications && ceoVerifications.layer_a_checks.includes('FAILED_SYNTAX')) {
            compilationBadge.textContent = 'FAILED';
            compilationBadge.className = 'file-badge failed';
        } else {
            compilationBadge.textContent = 'UNVERIFIED';
            compilationBadge.className = 'file-badge';
        }
    }

    // --- API CALLS ---
    async function fetchEmployees() {
        try {
            const response = await fetch('/api/employees');
            if (!response.ok) throw new Error('Network error');
            const data = await response.json();

            employeeCount.textContent = `${data.length} profiles`;

            if (data.length === 0) {
                employeeList.innerHTML = `<div class="empty-state">No employee cards registered yet. Run a factor/math task to spawn specialists!</div>`;
                return;
            }

            employeeList.innerHTML = data.map(emp => `
                <div class="glass-card employee-card ${emp.hires_count > 0 ? 'matched' : ''}" data-role="${emp.role}">
                    <div class="emp-header">
                        <div class="emp-role">${emp.role}</div>
                        <div class="emp-hires">${emp.hires_count} hires</div>
                    </div>
                    <div class="emp-prompt">${emp.system_prompt}</div>
                    <div class="emp-tags">
                        ${emp.keywords.map(kw => `<span class="emp-tag">${kw}</span>`).join('')}
                    </div>
                </div>
            `).join('');

        } catch (error) {
            console.error('Error fetching employees:', error);
        }
    }

    async function fetchBoard() {
        try {
            const response = await fetch('/api/board');
            if (!response.ok) throw new Error('Network error');
            const data = await response.json();

            // Update DOM states
            updateDesksUI(data.board_state, data.cto_deliverables, data.ceo_verifications);
            updateCompactionUI(data.chronicle);
            renderCodeSandboxViewer(data.cto_deliverables, data.ceo_verifications);
            updateExecDesks(data);

            // Fetch and update the active sandbox file content if it exists
            if (data.cto_deliverables && data.cto_deliverables.source_code_path) {
                const codeRes = await fetch(`/api/code?path=${encodeURIComponent(data.cto_deliverables.source_code_path)}`);
                if (codeRes.ok) {
                    const codeText = await codeRes.text();
                    codeContent.textContent = codeText;
                }
            }

            // CPO console keeps its short status from updateDesksUI; the full
            // documentation is shown in the rion_output.txt viewer. (Writing the long
            // doc here every poll fought updateDesksUI's short message -> flicker.)

            // Handle execution logs from backend
            if (data.logs && data.logs.length > localTerminalLogs.length) {
                const newLogs = data.logs.slice(localTerminalLogs.length);
                newLogs.forEach(log => {
                    let type = 'system';
                    if (log.includes('[CEO]')) type = 'ceo';
                    else if (log.includes('[CIO]')) type = 'cio';
                    else if (log.includes('[CTO]')) type = 'cto';
                    else if (log.includes('[CPO]')) type = 'cpo';
                    else if (log.includes('[BOARD]')) type = 'board';
                    else if (log.includes('PASSED')) type = 'success';
                    else if (log.includes('FAILED') || log.includes('ERROR')) type = 'alert';

                    appendTerminalLine(log, type);
                });
                localTerminalLogs = data.logs;
            }

            // Check if execution finished
            if (isExecuting && (data.board_state === 'COMPLETED' || data.board_state.includes('FAILED') || data.board_state.includes('ERROR'))) {
                stopExecutionState();
            }

        } catch (error) {
            console.error('Error fetching board:', error);
        }
    }

    function startExecutionState() {
        isExecuting = true;
        btnSubmit.disabled = true;
        promptInput.disabled = true;
        btnText.textContent = 'Processing...';
        btnSpinner.classList.remove('hidden');

        // Reset local terminal log list for the new run
        localTerminalLogs = [];

        // Increase polling frequency during execution (500ms)
        clearInterval(pollIntervalId);
        pollIntervalId = setInterval(fetchBoard, 500);
        appendTerminalLine('[SYSTEM] C-Suite orchestration launched.', 'system');
    }

    function stopExecutionState() {
        isExecuting = false;
        btnSubmit.disabled = false;
        promptInput.disabled = false;
        btnText.textContent = activeInputMode === 'csuite' ? 'Execute C-Suite' : 'Send';
        btnSpinner.classList.add('hidden');

        // Reload employee cards since a new card might have been spawned
        fetchEmployees();

        // Slow down polling when idle (2000ms)
        clearInterval(pollIntervalId);
        pollIntervalId = setInterval(fetchBoard, 2000);
        appendTerminalLine('[SYSTEM] Execution finished. C-Suite returned to IDLE.', 'system');
    }

    // --- INPUT CONSOLE MODE SELECTOR ---
    let activeInputMode = 'csuite';
    const modeBtnCsuite = document.getElementById('mode-btn-csuite');
    const modeBtnChat = document.getElementById('mode-btn-chat');
    const chatMemoryLabel = document.getElementById('chat-memory-label');
    const useRetrieval = document.getElementById('rion-use-retrieval');
    const chatLog = document.getElementById('rion-chat-log');

    function setInputMode(mode) {
        activeInputMode = mode;
        if (mode === 'csuite') {
            modeBtnCsuite.classList.add('active');
            modeBtnCsuite.style.background = 'rgba(255, 255, 255, 0.1)';
            modeBtnCsuite.style.color = 'var(--text-primary)';
            
            modeBtnChat.classList.remove('active');
            modeBtnChat.style.background = 'transparent';
            modeBtnChat.style.color = 'var(--text-muted)';
            
            promptInput.placeholder = "Enter task directive for C-Suite (e.g. 'Compute prime factors of 105' or 'Write a function to check prime numbers')...";
            btnText.textContent = isExecuting ? 'Processing...' : 'Execute C-Suite';
            chatMemoryLabel.style.display = 'none';
        } else {
            modeBtnChat.classList.add('active');
            modeBtnChat.style.background = 'rgba(255, 255, 255, 0.1)';
            modeBtnChat.style.color = 'var(--text-primary)';
            
            modeBtnCsuite.classList.remove('active');
            modeBtnCsuite.style.background = 'transparent';
            modeBtnCsuite.style.color = 'var(--text-muted)';
            
            promptInput.placeholder = "Ask Rion anything...";
            btnText.textContent = 'Send';
            chatMemoryLabel.style.display = 'flex';
        }
    }

    if (modeBtnCsuite && modeBtnChat) {
        modeBtnCsuite.addEventListener('click', () => setInputMode('csuite'));
        modeBtnChat.addEventListener('click', () => setInputMode('chat'));
    }

    function chatAppend(role, text) {
        const line = document.createElement('div');
        line.style.marginBottom = '0.6rem';
        const label = role === 'user' ? '▶ You' : '🧠 Rion';
        const color = role === 'user' ? '#a5b4fc' : '#6ee7b7';
        line.innerHTML = `<span style="color:${color};font-weight:bold;">${label}:</span> ${text}`;
        chatLog.appendChild(line);
        chatLog.scrollTop = chatLog.scrollHeight;
    }

    // --- FORM SUBMIT EVENT ---
    promptForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const prompt = promptInput.value.trim();
        if (!prompt) return;

        if (activeInputMode === 'csuite') {
            if (isExecuting) return;
            startExecutionState();
            promptInput.value = '';

            try {
                const response = await fetch('/api/run', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ prompt })
                });

                if (!response.ok) {
                    const errorData = await response.json();
                    appendTerminalLine(`[ALERT] Execution failed to launch: ${errorData.error}`, 'alert');
                    stopExecutionState();
                }
            } catch (error) {
                appendTerminalLine(`[ALERT] Network connection error: ${error.message}`, 'alert');
                stopExecutionState();
            }
        } else {
            // Chat mode
            promptInput.value = '';
            chatAppend('user', prompt);

            btnSubmit.disabled = true;
            btnText.textContent = '…';

            try {
                const res = await fetch('/api/generate', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        prompt,
                        max_new_tokens: 200,
                        temperature: 0.8,
                        top_k: 50,
                        use_retrieval: useRetrieval.checked,
                    }),
                });
                const data = await res.json();
                if (data.response !== undefined) {
                    chatAppend('rion', data.response);
                } else {
                    chatAppend('rion', `[error] ${data.error || 'Unknown error'}`);
                }
            } catch (err) {
                chatAppend('rion', `[error] ${err.message}`);
            } finally {
                btnSubmit.disabled = false;
                btnText.textContent = 'Send';
            }
        }
    });

    // --- PRETRAINING CONTROL & MONITOR ---
    const pretrainStatusBadge = document.getElementById('pretrain-status-badge');
    const pretrainStepText    = document.getElementById('pretrain-step-text');
    const pretrainToksText    = document.getElementById('pretrain-toks-text');
    const pretrainLossText    = document.getElementById('pretrain-loss-text');
    const pretrainGpuText     = document.getElementById('pretrain-gpu-text');
    const pretrainPercentText = document.getElementById('pretrain-percent-text');
    const pretrainProgressBar = document.getElementById('pretrain-progress-bar');
    const chkGpu5070          = document.getElementById('chk-gpu-5070');
    const chkGpuBlackwell     = document.getElementById('chk-gpu-blackwell');
    const chkMuon             = document.getElementById('chk-muon');
    const btnPretrainAction   = document.getElementById('btn-pretrain-action');

    let isToggling = false;
    let hasInitializedGpuCheckboxes = false;

    async function fetchPretrainStatus() {
        try {
            const res = await fetch('/api/pretrain/status');
            if (!res.ok) return;
            const data = await res.json();
            renderPretrainStatus(data);
        } catch (err) {
            console.error('Error fetching pretrain status:', err);
        }
    }

    function renderPretrainStatus(data) {
        // Render Status Badge
        pretrainStatusBadge.textContent = data.status.toUpperCase();
        pretrainStatusBadge.className = 'badge'; // Reset classes
        if (data.status === 'running') {
            pretrainStatusBadge.classList.add('green-badge');
            if (data.gpu_mode === 'both') {
                pretrainStatusBadge.classList.add('pulse');
            }
        } else if (data.status === 'paused') {
            pretrainStatusBadge.classList.add('yellow-badge');
        } else {
            pretrainStatusBadge.classList.add('blue-badge');
        }

        // Render Step Count
        const currentStep = data.step;
        const maxSteps = data.max_steps;
        pretrainStepText.textContent = `${currentStep.toLocaleString()} / ${maxSteps.toLocaleString()}`;

        // Render Percent
        const percent = ((currentStep / maxSteps) * 100).toFixed(1);
        pretrainPercentText.textContent = `${percent}%`;
        pretrainProgressBar.style.width = `${percent}%`;

        // Render Speed & Loss
        pretrainToksText.textContent = `${data.tok_s.toLocaleString()} tok/s`;
        pretrainLossText.textContent = `${data.loss.toFixed(4)} / PPL ${data.ppl}`;

        // Render Active GPU(s)
        if (data.gpu_mode === 'both') {
            pretrainGpuText.textContent = '5070 Ti + Blackwell';
            pretrainGpuText.style.color = 'var(--accent-magenta)';
        } else if (data.gpu_mode === '5070') {
            pretrainGpuText.textContent = 'RTX 5070 Ti Only';
            pretrainGpuText.style.color = 'var(--accent-yellow)';
        } else {
            pretrainGpuText.textContent = 'Blackwell Only';
            pretrainGpuText.style.color = 'var(--accent-cyan)';
        }

        // Action Button Text & Style
        if (data.status === 'running') {
            btnPretrainAction.textContent = 'Pause';
            btnPretrainAction.style.background = 'rgba(243, 29, 61, 0.2)';
            btnPretrainAction.style.borderColor = 'var(--accent-red)';
            btnPretrainAction.style.color = 'var(--accent-red)';
        } else {
            btnPretrainAction.textContent = 'Resume';
            btnPretrainAction.style.background = 'rgba(12, 224, 118, 0.2)';
            btnPretrainAction.style.borderColor = 'var(--accent-green)';
            btnPretrainAction.style.color = 'var(--accent-green)';
        }

        // Update checkboxes if not currently toggling, and either training is running or we haven't initialized them yet
        if (!isToggling && (data.status === 'running' || !hasInitializedGpuCheckboxes)) {
            if (data.gpu_mode === 'both') {
                chkGpu5070.checked = true;
                chkGpuBlackwell.checked = true;
            } else if (data.gpu_mode === '5070') {
                chkGpu5070.checked = true;
                chkGpuBlackwell.checked = false;
            } else {
                chkGpu5070.checked = false;
                chkGpuBlackwell.checked = true;
            }
            chkGpu5070.disabled = false;
            chkGpuBlackwell.disabled = false;
            hasInitializedGpuCheckboxes = true;
        }

        // Sync stats to the Pretrain Console tab fields
        const ptProgressPct = document.getElementById('pt-progress-pct');
        const ptEtaVal = document.getElementById('pt-eta-val');
        const ptValLossSub = document.getElementById('pt-val-loss-sub');
        const ptStatusSub = document.getElementById('pt-status-sub');

        if (ptProgressPct) {
            const pct = ((currentStep / maxSteps) * 100).toFixed(1);
            ptProgressPct.textContent = `${pct}% Complete`;
        }
        
        if (ptEtaVal) {
            // Calculate ETA
            if (data.status === 'running' && data.tok_s > 0) {
                const remainingSteps = maxSteps - currentStep;
                const tokensPerStep = 64 * 1024; // effective batch size * context length
                const remainingTokens = remainingSteps * tokensPerStep;
                const remainingSecs = remainingTokens / data.tok_s;
                
                if (remainingSecs > 0) {
                    const hours = Math.floor(remainingSecs / 3600);
                    const mins = Math.floor((remainingSecs % 3600) / 60);
                    ptEtaVal.textContent = `ETA: ~${hours}h ${mins}m remaining`;
                } else {
                    ptEtaVal.textContent = 'ETA: Complete';
                }
            } else {
                ptEtaVal.textContent = 'ETA: Unknown';
            }
        }

        if (ptValLossSub) {
            if (data.latest_val_loss) {
                ptValLossSub.textContent = `Val Loss: ${data.latest_val_loss.toFixed(4)} (Step ${data.latest_val_step})`;
            } else {
                ptValLossSub.textContent = 'Val Loss: Unverified';
            }
        }

        if (ptStatusSub) {
            ptStatusSub.textContent = `Status: ${data.status.toUpperCase()}`;
        }
    }

    async function handleGpuChange() {
        if (isToggling) return;

        let targetMode = 'blackwell';
        if (chkGpu5070.checked && chkGpuBlackwell.checked) {
            targetMode = 'both';
        } else if (chkGpu5070.checked) {
            targetMode = '5070';
        } else if (chkGpuBlackwell.checked) {
            targetMode = 'blackwell';
        } else {
            // Cannot uncheck both, force Blackwell back on
            chkGpuBlackwell.checked = true;
            targetMode = 'blackwell';
        }

        const isRunning = pretrainStatusBadge.textContent.toLowerCase() === 'running';

        if (isRunning) {
            isToggling = true;
            chkGpu5070.disabled = true;
            chkGpuBlackwell.disabled = true;
            appendTerminalLine(`[SYSTEM] Initiating GPU configuration cutover to ${targetMode.toUpperCase()}...`, 'system');

            try {
                const res = await fetch('/api/pretrain/toggle', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ mode: targetMode })
                });
                const data = await res.json();
                appendTerminalLine(`[SYSTEM] Cutover successful. Mode is now ${data.new_mode.toUpperCase()}.`, 'success');
                await fetchPretrainStatus();
            } catch (err) {
                appendTerminalLine(`[ALERT] Error toggling GPU mode: ${err.message}`, 'alert');
            } finally {
                isToggling = false;
                chkGpu5070.disabled = false;
                chkGpuBlackwell.disabled = false;
            }
        } else {
            appendTerminalLine(`[SYSTEM] GPU mode pre-selected: ${targetMode.toUpperCase()}`, 'system');
        }
    }

    chkGpu5070.addEventListener('change', handleGpuChange);
    chkGpuBlackwell.addEventListener('change', handleGpuChange);

    btnPretrainAction.addEventListener('click', async () => {
        const status = pretrainStatusBadge.textContent.toLowerCase();
        const targetAction = status === 'running' ? 'pause' : 'start';

        let targetMode = 'blackwell';
        if (chkGpu5070.checked && chkGpuBlackwell.checked) {
            targetMode = 'both';
        } else if (chkGpu5070.checked) {
            targetMode = '5070';
        } else if (chkGpuBlackwell.checked) {
            targetMode = 'blackwell';
        }

        const useMuon = chkMuon && chkMuon.checked;
        if (useMuon && targetAction === 'start') {
            targetMode = 'blackwell';  // Muon is single-GPU (Blackwell) only
            appendTerminalLine('[SYSTEM] Optimizer: MUON — fresh run in rion-500m-muon, Blackwell only.', 'system');
        }
        appendTerminalLine(`[SYSTEM] Sending pretraining action: ${targetAction.toUpperCase()}...`, 'system');
        if (targetAction === 'pause') { pretrainStatusBadge.textContent = 'PAUSING'; btnPretrainAction.disabled = true; }

        try {
            const res = await fetch('/api/pretrain/action', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ action: targetAction, mode: targetMode, optimizer: useMuon ? 'muon' : 'adamw' })
            });
            const data = await res.json();
            if (data.status === 'pause_requested' || data.status === 'paused_successfully') {
                appendTerminalLine('[SYSTEM] Pause requested — RION will checkpoint at the next step.', 'success');
            } else if (data.status === 'started') {
                appendTerminalLine(`[SYSTEM] Pretraining resumed in mode ${targetMode.toUpperCase()}.`, 'success');
            } else if (data.status === 'already_stopped') {
                appendTerminalLine('[SYSTEM] No active pretraining process to pause.', 'system');
            } else if (data.status === 'already_running') {
                appendTerminalLine('[SYSTEM] Pretraining is already running.', 'system');
            } else {
                appendTerminalLine(`[SYSTEM] Action result: ${data.status || 'Success'}`, 'system');
            }
            btnPretrainAction.disabled = false;
            await fetchPretrainStatus();
        } catch (err) {
            btnPretrainAction.disabled = false;
            appendTerminalLine(`[ALERT] Error performing pretrain action: ${err.message}`, 'alert');
        }
    });

    // --- SIDEBAR NAVIGATION TABS ---
    const btnNavCsuite = document.getElementById('btn-nav-csuite');
    const btnNavPretrain = document.getElementById('btn-nav-pretrain');
    const btnNavLibrary = document.getElementById('btn-nav-library');
    const viewCsuite = document.getElementById('view-csuite');
    const viewPretrain = document.getElementById('view-pretrain');
    const viewLibrary = document.getElementById('view-library');

    btnNavCsuite.addEventListener('click', () => {
        btnNavCsuite.classList.add('active');
        btnNavPretrain.classList.remove('active');
        btnNavLibrary.classList.remove('active');
        viewCsuite.classList.add('active');
        viewCsuite.classList.remove('hidden'); // Deep Research tab adds 'hidden' to all views; clear it on return or .hidden(!important) keeps the panel blank
        viewPretrain.classList.add('hidden');
        viewPretrain.classList.remove('active');
        viewLibrary.classList.add('hidden');
        viewLibrary.classList.remove('active');
    });

    btnNavPretrain.addEventListener('click', () => {
        btnNavPretrain.classList.add('active');
        btnNavCsuite.classList.remove('active');
        btnNavLibrary.classList.remove('active');
        viewPretrain.classList.add('active');
        viewPretrain.classList.remove('hidden');
        viewCsuite.classList.remove('active');
        viewLibrary.classList.add('hidden');
        viewLibrary.classList.remove('active');
        
        // Instantly refresh pretraining view elements when activated
        fetchPretrainLogs();
        fetchCheckpoints();
        fetchPretrainHistory();
    });

    btnNavLibrary.addEventListener('click', () => {
        btnNavLibrary.classList.add('active');
        btnNavCsuite.classList.remove('active');
        btnNavPretrain.classList.remove('active');
        viewLibrary.classList.add('active');
        viewLibrary.classList.remove('hidden');
        viewCsuite.classList.remove('active');
        viewPretrain.classList.add('hidden');
        viewPretrain.classList.remove('active');
        
        fetchVaultFiles();
    });

    // --- VAULT LIBRARY FUNCTIONALITY ---
    let allVaultFiles = [];

    async function fetchVaultFiles() {
        const container = document.getElementById('library-tree-container');
        if (container) {
            container.innerHTML = '<div class="empty-state">Loading notes...</div>';
        }
        try {
            const res = await fetch('/api/vault/files');
            if (!res.ok) return;
            const data = await res.json();
            allVaultFiles = data.files;
            renderVaultTree(allVaultFiles);
        } catch (err) {
            console.error('Error fetching vault files:', err);
        }
    }

    function renderVaultTree(files) {
        const container = document.getElementById('library-tree-container');
        if (!container) return;

        if (files.length === 0) {
            container.innerHTML = '<div class="empty-state">No Markdown files found in rion_memory/</div>';
            return;
        }

        // Group files by folder
        const folders = {};
        const rootFiles = [];

        files.forEach(f => {
            if (f.folder) {
                if (!folders[f.folder]) folders[f.folder] = [];
                folders[f.folder].push(f);
            } else {
                rootFiles.push(f);
            }
        });

        let html = '';

        // Render folders and their files
        Object.keys(folders).sort().forEach(folderName => {
            html += `<div class="library-tree-folder">${folderName}</div>`;
            folders[folderName].forEach(file => {
                html += `
                    <div class="library-tree-item" data-path="${file.rel_path}">
                        <span class="item-icon">📄</span>
                        <span class="item-name">${file.name}</span>
                        ${file.description ? `<span class="item-desc">${escHtml(file.description)}</span>` : ''}
                    </div>
                `;
            });
        });

        // Render root files
        if (rootFiles.length > 0) {
            html += `<div class="library-tree-folder">Root</div>`;
            rootFiles.forEach(file => {
                html += `
                    <div class="library-tree-item" data-path="${file.rel_path}">
                        <span class="item-icon">📄</span>
                        <span class="item-name">${file.name}</span>
                        ${file.description ? `<span class="item-desc">${escHtml(file.description)}</span>` : ''}
                    </div>
                `;
            });
        }

        container.innerHTML = html;

        // Add event listeners to the items
        container.querySelectorAll('.library-tree-item').forEach(item => {
            item.addEventListener('click', () => {
                container.querySelectorAll('.library-tree-item').forEach(i => i.classList.remove('active'));
                item.classList.add('active');
                openVaultFile(item.getAttribute('data-path'));
            });
        });
    }

    async function openVaultFile(path) {
        const titleEl = document.getElementById('library-active-file-title');
        const badgeEl = document.getElementById('library-file-path-badge');
        const contentEl = document.getElementById('library-file-content');

        if (!titleEl || !badgeEl || !contentEl) return;

        titleEl.textContent = 'Loading file...';
        badgeEl.textContent = path;
        contentEl.textContent = '';

        try {
            const res = await fetch(`/api/vault/file?path=${encodeURIComponent(path)}`);
            if (!res.ok) throw new Error('Failed to load file');
            const markdown = await res.text();
            
            const parts = path.split('/');
            titleEl.textContent = parts[parts.length - 1];
            contentEl.textContent = markdown;
        } catch (err) {
            titleEl.textContent = 'Error loading file';
            contentEl.textContent = `Error: ${err.message}`;
        }
    }

    // Search bar logic
    const searchInput = document.getElementById('library-search-input');
    let searchTimeout = null;

    if (searchInput) {
        searchInput.addEventListener('input', () => {
            clearTimeout(searchTimeout);
            const query = searchInput.value.trim();

            if (!query) {
                renderVaultTree(allVaultFiles);
                return;
            }

            searchTimeout = setTimeout(async () => {
                try {
                    const res = await fetch(`/api/vault/search?q=${encodeURIComponent(query)}`);
                    if (!res.ok) return;
                    const data = await res.json();
                    renderSearchResults(data.results);
                } catch (err) {
                    console.error('Error searching vault:', err);
                }
            }, 300);
        });
    }

    function renderSearchResults(results) {
        const container = document.getElementById('library-tree-container');
        if (!container) return;

        if (results.length === 0) {
            container.innerHTML = '<div class="empty-state">No matching notes found.</div>';
            return;
        }

        container.innerHTML = `
            <div class="library-tree-folder" style="color: var(--accent-yellow); border-left-color: var(--accent-yellow);">Search Results</div>
            ${results.map(res => `
                <div class="library-tree-item search-result-item" data-path="${res.rel_path}" style="flex-direction: column; align-items: flex-start; gap: 4px; padding: 10px;">
                    <div style="display: flex; align-items: center; gap: 8px; font-weight: 600; width: 100%;">
                        <span>📄</span>
                        <span class="item-name" style="color: var(--text-primary); font-size: 13px;">${res.name}</span>
                    </div>
                    <div style="font-size: 11px; color: var(--text-dark); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; width: 100%; padding-left: 20px;">
                        ${res.snippet}
                    </div>
                </div>
            `).join('')}
        `;

        container.querySelectorAll('.library-tree-item').forEach(item => {
            item.addEventListener('click', () => {
                container.querySelectorAll('.library-tree-item').forEach(i => i.classList.remove('active'));
                item.classList.add('active');
                openVaultFile(item.getAttribute('data-path'));
            });
        });
    }

    // --- PRETRAIN VIEW LOGS & CHART DRAWING ---
    async function fetchPretrainLogs() {
        try {
            const res = await fetch('/api/pretrain/logs');
            if (!res.ok) return;
            const data = await res.json();
            renderPretrainLogs(data.logs);
        } catch (err) {
            console.error('Error fetching pretrain logs:', err);
        }
    }

    function renderPretrainLogs(logs) {
        const viewer = document.getElementById('pretrain-log-viewer');
        if (!viewer) return;
        
        const isScrolledToBottom = viewer.scrollHeight - viewer.clientHeight <= viewer.scrollTop + 50;
        viewer.textContent = logs.join('');
        if (isScrolledToBottom) {
            viewer.scrollTop = viewer.scrollHeight;
        }
    }

    async function fetchCheckpoints() {
        try {
            const res = await fetch('/api/pretrain/checkpoints');
            if (!res.ok) return;
            const data = await res.json();
            renderCheckpoints(data.checkpoints);
        } catch (err) {
            console.error('Error fetching checkpoints:', err);
        }
    }

    function renderCheckpoints(checkpoints) {
        const tbody = document.getElementById('checkpoint-list-body');
        if (!tbody) return;
        if (!checkpoints || checkpoints.length === 0) {
            tbody.innerHTML = '<tr><td colspan="3" class="empty-table-row">No checkpoints found. State files will appear here as step checkpoints are reached.</td></tr>';
            return;
        }

        tbody.innerHTML = checkpoints.map(ckpt => {
            const sizeMB = (ckpt.size / (1024 * 1024)).toFixed(1);
            const date = new Date(ckpt.mtime * 1000).toLocaleString();
            return `
                <tr>
                    <td style="font-family: var(--font-mono); color: var(--accent-cyan); font-weight: 500;">${ckpt.name}</td>
                    <td style="font-family: var(--font-mono);">${sizeMB} MB</td>
                    <td>${date}</td>
                </tr>
            `;
        }).join('');
    }

    async function fetchPretrainHistory() {
        try {
            const res = await fetch('/api/pretrain/history');
            if (!res.ok) return;
            const data = await res.json();
            drawPretrainChart(data);
        } catch (err) {
            console.error('Error fetching pretrain chart history:', err);
        }
    }

    function drawPretrainChart(history) {
        const svg = document.getElementById('pretrain-loss-chart');
        if (!svg || !history.steps || history.steps.length === 0) {
            svg.innerHTML = '<text x="300" y="150" fill="var(--text-dark)" font-size="14" text-anchor="middle">No training log data yet.</text>';
            document.getElementById('chart-data-points').textContent = '0 evaluations';
            return;
        }

        const dataPointsCount = history.steps.length;
        document.getElementById('chart-data-points').textContent = `${dataPointsCount} evaluations`;

        const steps = history.steps;
        const trainLoss = history.train_loss || [];
        const valLoss = history.val_loss || [];

        const minStep = steps[0];
        const maxStep = steps[steps.length - 1];
        
        let maxLoss = 5.0;
        let minLoss = 1.0;
        const allLosses = [...trainLoss, ...valLoss].filter(l => !isNaN(l) && l !== null);
        if (allLosses.length > 0) {
            maxLoss = Math.max(...allLosses);
            minLoss = Math.min(...allLosses);
        }
        
        const lossDiff = maxLoss - minLoss;
        maxLoss += lossDiff * 0.1 || 0.5;
        minLoss = Math.max(0, minLoss - lossDiff * 0.1 || 0.1);

        const width = 600;
        const height = 300;
        const paddingLeft = 45;
        const paddingRight = 20;
        const paddingTop = 20;
        const paddingBottom = 40;

        const graphWidth = width - paddingLeft - paddingRight;
        const graphHeight = height - paddingTop - paddingBottom;

        const getX = (step) => {
            if (maxStep === minStep) return paddingLeft;
            return paddingLeft + ((step - minStep) / (maxStep - minStep)) * graphWidth;
        };

        const getY = (loss) => {
            if (maxLoss === minLoss) return paddingTop + graphHeight / 2;
            return paddingTop + graphHeight - ((loss - minLoss) / (maxLoss - minLoss)) * graphHeight;
        };

        let svgContent = '';

        // Draw grid lines and Y axis labels
        const yTicksCount = 5;
        for (let i = 0; i <= yTicksCount; i++) {
            const val = minLoss + (i / yTicksCount) * (maxLoss - minLoss);
            const y = getY(val);
            svgContent += `<line x1="${paddingLeft}" y1="${y}" x2="${width - paddingRight}" y2="${y}" class="chart-grid-line" />`;
            svgContent += `<text x="${paddingLeft - 10}" y="${y + 3}" class="chart-text" text-anchor="end">${val.toFixed(2)}</text>`;
        }

        // Draw X axis labels (steps)
        const xTicksCount = 4;
        for (let i = 0; i <= xTicksCount; i++) {
            const val = minStep + (i / xTicksCount) * (maxStep - minStep);
            const x = getX(val);
            svgContent += `<line x1="${x}" y1="${paddingTop}" x2="${x}" y2="${height - paddingBottom}" class="chart-grid-line" />`;
            
            let label = val.toString();
            if (val >= 1000) {
                label = (val / 1000).toFixed(0) + 'k';
            }
            svgContent += `<text x="${x}" y="${height - paddingBottom + 15}" class="chart-text" text-anchor="middle">${label}</text>`;
        }

        // Generate line paths
        const buildPath = (data) => {
            let path = '';
            let validPoints = 0;
            for (let i = 0; i < data.length; i++) {
                if (data[i] === undefined || data[i] === null || isNaN(data[i])) continue;
                const x = getX(steps[i]);
                const y = getY(data[i]);
                if (validPoints === 0) {
                    path += `M ${x} ${y}`;
                } else {
                    path += ` L ${x} ${y}`;
                }
                validPoints++;
            }
            return path;
        };

        if (trainLoss.length > 0) {
            svgContent += `<path d="${buildPath(trainLoss)}" class="chart-line-train" />`;
        }
        if (valLoss.length > 0) {
            svgContent += `<path d="${buildPath(valLoss)}" class="chart-line-val" />`;
        }

        // Render Legend inside SVG
        svgContent += `
            <g transform="translate(${width - 160}, 15)">
                <rect width="145" height="45" fill="rgba(0,0,0,0.45)" stroke="rgba(255,255,255,0.08)" rx="4" />
                
                <line x1="12" y1="14" x2="27" y2="14" stroke="var(--accent-yellow)" stroke-width="2.5" />
                <text x="34" y="17" fill="var(--text-muted)" font-size="10" font-family="var(--font-sans)">Train Loss</text>
                
                <line x1="12" y1="30" x2="27" y2="30" stroke="var(--accent-cyan)" stroke-width="2.5" />
                <text x="34" y="33" fill="var(--text-muted)" font-size="10" font-family="var(--font-sans)">Val Loss</text>
            </g>
        `;

        svg.innerHTML = svgContent;
    }

    // Tab-aware dynamic polling loops
    setInterval(() => {
        if (viewPretrain && viewPretrain.classList.contains('active')) {
            fetchPretrainLogs();
        }
    }, 2000);

    setInterval(() => {
        if (viewPretrain && viewPretrain.classList.contains('active')) {
            fetchCheckpoints();
        }
    }, 5000);

    setInterval(() => {
        if (viewPretrain && viewPretrain.classList.contains('active')) {
            fetchPretrainHistory();
        }
    }, 10000);

    // --- INITIALIZATION ---
    fetchEmployees();
    fetchBoard();
    fetchPretrainStatus();

    // Start idle polling
    pollIntervalId = setInterval(fetchBoard, 2000);
    setInterval(fetchPretrainStatus, 2500);
});

/* ===== cycle61 Phase 1: grounding strip (P2) + library edit/save (P3) ===== */
(function () {
  function ready(fn){ if (document.readyState !== 'loading') fn(); else document.addEventListener('DOMContentLoaded', fn); }
  ready(function () {
    // --- Grounding strip ---
    var strip = document.getElementById('grounding-strip');
    if (strip) {
      var toggle = document.getElementById('grounding-toggle');
      var nsEl = document.getElementById('grounding-northstar');
      var coreEl = document.getElementById('grounding-core');
      var KEY = 'rion_grounding_collapsed';
      if (localStorage.getItem(KEY) === 'false') strip.classList.remove('collapsed');
      if (toggle) toggle.addEventListener('click', function () {
        strip.classList.toggle('collapsed');
        localStorage.setItem(KEY, strip.classList.contains('collapsed'));
      });
      fetch('/api/grounding').then(function (r) { return r.ok ? r.json() : null; }).then(function (g) {
        if (!g) { strip.style.display = 'none'; return; }
        if (nsEl) nsEl.textContent = g.north_star || '';
        if (coreEl) coreEl.innerHTML = (g.core_notes || []).map(function (n) {
          return '<div class="grounding-core-item"><span class="gci-name">' + escHtml(n.name) +
                 '</span><span class="gci-desc">' + escHtml(n.description || '') + '</span></div>';
        }).join('');
      }).catch(function () { strip.style.display = 'none'; });
    }

    // --- Library edit / save ---
    var editBtn = document.getElementById('library-edit-btn');
    var saveBtn = document.getElementById('library-save-btn');
    var cancelBtn = document.getElementById('library-cancel-btn');
    var statusEl = document.getElementById('library-save-status');
    var pre = document.getElementById('library-file-content');
    var editor = document.getElementById('library-file-editor');
    var badge = document.getElementById('library-file-path-badge');
    if (editBtn && editor && pre && saveBtn && cancelBtn) {
      function setMode(editing) {
        pre.classList.toggle('hidden', editing);
        editor.classList.toggle('hidden', !editing);
        editBtn.classList.toggle('hidden', editing);
        saveBtn.classList.toggle('hidden', !editing);
        cancelBtn.classList.toggle('hidden', !editing);
      }
      // A note was opened -> enable Edit (tree re-renders, so use delegation)
      document.addEventListener('click', function (e) {
        if (e.target.closest && e.target.closest('.library-tree-item')) {
          setTimeout(function () { editBtn.disabled = false; setMode(false); if (statusEl) statusEl.textContent = ''; }, 60);
        }
      });
      editBtn.addEventListener('click', function () { editor.value = pre.textContent; setMode(true); });
      cancelBtn.addEventListener('click', function () { setMode(false); });
      saveBtn.addEventListener('click', function () {
        var path = badge ? badge.textContent.trim() : '';
        if (!path || path === 'No File Open') return;
        statusEl.textContent = 'Saving…';
        fetch('/api/vault/file', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ path: path, content: editor.value })
        }).then(function (r) {
          if (!r.ok) throw new Error('HTTP ' + r.status);
          pre.textContent = editor.value; setMode(false);
          statusEl.textContent = '✓ Saved'; setTimeout(function () { statusEl.textContent = ''; }, 2500);
        }).catch(function (err) { statusEl.textContent = '✗ ' + err.message; });
      });
    }
  });
})();

/* ===== cycle61 Phase 2: backlinks + graph (P4) ===== */
(function () {
  function ready(fn){ if (document.readyState !== 'loading') fn(); else document.addEventListener('DOMContentLoaded', fn); }
  ready(function () {
    var graphTab = document.querySelector('.lv-tab[data-lv="graph"]');
    if (!graphTab) return;
    var tabs = document.querySelectorAll('.lv-tab');
    var wrapper = document.querySelector('.library-file-content-wrapper');
    var graphCont = document.getElementById('library-graph');
    var linkedBox = document.getElementById('library-linked');
    var titleEl = document.getElementById('library-active-file-title');
    var badge = document.getElementById('library-file-path-badge');
    var pre = document.getElementById('library-file-content');
    var editor = document.getElementById('library-file-editor');
    var editBtn = document.getElementById('library-edit-btn');
    var saveBtn = document.getElementById('library-save-btn');
    var cancelBtn = document.getElementById('library-cancel-btn');
    var graphData = null, graphRendered = false;

    function escAttr(s){ return escHtml(s).replace(/'/g, '&#39;'); }
    function loadGraph(){
      return fetch('/api/vault/graph').then(function (r){ return r.ok ? r.json() : null; })
        .then(function (g){ graphData = g; return g; }).catch(function (){ return null; });
    }
    function switchTab(which){
      tabs.forEach(function (t){ t.classList.toggle('active', t.getAttribute('data-lv') === which); });
      var thinkCont = document.getElementById('library-thinking');
      if (which === 'graph'){
        if (wrapper) wrapper.classList.add('hidden');
        if (thinkCont) thinkCont.classList.add('hidden');
        graphCont.classList.remove('hidden');
        if (!graphRendered){ (graphData ? Promise.resolve(graphData) : loadGraph()).then(function (){ renderGraph(); graphRendered = true; }); }
      } else if (which === 'thinking'){
        if (wrapper) wrapper.classList.add('hidden');
        graphCont.classList.add('hidden');
        if (thinkCont){ thinkCont.classList.remove('hidden'); renderThinking(thinkCont); }
      } else {
        graphCont.classList.add('hidden');
        if (thinkCont) thinkCont.classList.add('hidden');
        if (wrapper) wrapper.classList.remove('hidden');
      }
    }
    function renderThinking(cont){
      fetch('/api/vault/thinking').then(function (r){ return r.ok ? r.json() : { files: [] }; }).then(function (d){
        var files = d.files || [];
        cont.innerHTML = '<div class="thinking-head">🧠 Thinking — RION scratch space (separated from committed memory)</div>' +
          (files.length ? files.map(function (f){ return '<div class="thinking-item" data-path="' + escAttr(f.rel_path) + '"><span class="ti-name">' + escHtml(f.name) + '</span><span class="ti-desc">' + escHtml(f.description || '') + '</span></div>'; }).join('') : '<div class="empty-state">No scratch notes yet.</div>');
        cont.querySelectorAll('.thinking-item').forEach(function (el){ el.addEventListener('click', function (){ openPath(el.getAttribute('data-path')); }); });
      });
    }
    tabs.forEach(function (t){ t.addEventListener('click', function (){ switchTab(t.getAttribute('data-lv')); }); });

    function openPath(path){
      switchTab('note');
      fetch('/api/vault/file?path=' + encodeURIComponent(path)).then(function (r){ if (!r.ok) throw 0; return r.text(); }).then(function (md){
        if (titleEl) titleEl.textContent = path.split('/').pop();
        if (badge) badge.textContent = path;
        if (pre){ pre.textContent = md; pre.classList.remove('hidden'); }
        if (editor) editor.classList.add('hidden');
        if (editBtn){ editBtn.classList.remove('hidden'); editBtn.disabled = false; }
        if (saveBtn) saveBtn.classList.add('hidden');
        if (cancelBtn) cancelBtn.classList.add('hidden');
        document.querySelectorAll('.library-tree-item').forEach(function (i){ i.classList.toggle('active', i.getAttribute('data-path') === path); });
        renderLinked(path);
      }).catch(function (){});
    }
    function chip(item){
      if (item.path) return '<button class="link-chip" data-path="' + escAttr(item.path) + '">' + escHtml(item.title) + '</button>';
      return '<span class="link-chip unresolved" title="unresolved link">' + escHtml(item.title) + ' ⚠</span>';
    }
    function renderLinked(path){
      if (!linkedBox) return;
      var info = graphData && graphData.notes ? graphData.notes[path] : null;
      if (!info){ linkedBox.innerHTML = ''; return; }
      var fwd = info.forward || [], back = info.backlinks || [];
      linkedBox.innerHTML =
        '<div class="linked-group"><div class="linked-label">→ Links to (' + fwd.length + ')</div><div class="linked-chips">' + (fwd.map(chip).join('') || '<span class="linked-none">none</span>') + '</div></div>' +
        '<div class="linked-group"><div class="linked-label">← Linked from (' + back.length + ')</div><div class="linked-chips">' + (back.map(chip).join('') || '<span class="linked-none">none</span>') + '</div></div>';
      linkedBox.querySelectorAll('.link-chip[data-path]').forEach(function (b){ b.addEventListener('click', function (){ openPath(b.getAttribute('data-path')); }); });
    }
    function renderGraph(){
      if (!graphCont || !graphData){ if (graphCont) graphCont.innerHTML = '<div class="empty-state">No graph data.</div>'; return; }
      var nodes = graphData.nodes || [], edges = graphData.edges || [];
      if (!nodes.length){ graphCont.innerHTML = '<div class="empty-state">No notes to graph.</div>'; return; }
      var W = 820, H = 600, cx = W / 2, cy = H / 2, R = Math.min(W, H) / 2 - 70, pos = {};
      nodes.forEach(function (n, i){ var a = 2 * Math.PI * i / nodes.length - Math.PI / 2; pos[n.id] = { x: cx + R * Math.cos(a), y: cy + R * Math.sin(a) }; });
      var maxDeg = Math.max(1, Math.max.apply(null, nodes.map(function (n){ return n.degree || 0; })));
      var svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" width="100%" height="100%" preserveAspectRatio="xMidYMid meet">';
      edges.forEach(function (e){ var s = pos[e.source], t = pos[e.target]; if (s && t) svg += '<line x1="' + s.x.toFixed(1) + '" y1="' + s.y.toFixed(1) + '" x2="' + t.x.toFixed(1) + '" y2="' + t.y.toFixed(1) + '" class="gedge" />'; });
      nodes.forEach(function (n){ var p = pos[n.id], r = 5 + 8 * ((n.degree || 0) / maxDeg), label = n.title.length > 16 ? n.title.slice(0, 15) + '…' : n.title;
        svg += '<g class="gnode" data-path="' + escAttr(n.id) + '"><circle cx="' + p.x.toFixed(1) + '" cy="' + p.y.toFixed(1) + '" r="' + r.toFixed(1) + '"><title>' + escHtml(n.title) + ' (' + (n.degree || 0) + ')</title></circle>' +
          '<text x="' + p.x.toFixed(1) + '" y="' + (p.y - r - 3).toFixed(1) + '" text-anchor="middle" class="gtext">' + escHtml(label) + '</text></g>'; });
      svg += '</svg>';
      graphCont.innerHTML = svg;
      graphCont.querySelectorAll('.gnode').forEach(function (g){ g.addEventListener('click', function (){ openPath(g.getAttribute('data-path')); }); });
    }
    document.addEventListener('click', function (e){
      var item = e.target.closest ? e.target.closest('.library-tree-item') : null;
      if (item){ var path = item.getAttribute('data-path'); (graphData ? Promise.resolve(graphData) : loadGraph()).then(function (){ setTimeout(function (){ renderLinked(path); }, 70); }); }
    });
  });
})();

/* ===== cycle61 Phase 3: command palette (P5) ===== */
(function () {
  function ready(fn){ if (document.readyState !== 'loading') fn(); else document.addEventListener('DOMContentLoaded', fn); }
  ready(function () {
    var pal = document.getElementById('cmd-palette');
    if (!pal) return;
    var search = document.getElementById('cmd-search');
    var list = document.getElementById('cmd-list');
    var runBox = document.getElementById('cmd-run');
    var runName = document.getElementById('cmd-run-name');
    var input = document.getElementById('cmd-input');
    var execBtn = document.getElementById('cmd-execute');
    var backBtn = document.getElementById('cmd-back');
    var result = document.getElementById('cmd-result');
    var newBtn = document.getElementById('cmd-new-btn');
    var newForm = document.getElementById('cmd-new-form');
    var nName = document.getElementById('cmd-new-name');
    var nDesc = document.getElementById('cmd-new-desc');
    var nAction = document.getElementById('cmd-new-action');
    var nPrompt = document.getElementById('cmd-new-prompt');
    var nSave = document.getElementById('cmd-new-save');
    var nCancel = document.getElementById('cmd-new-cancel');
    var nStatus = document.getElementById('cmd-new-status');
    var commands = [], filtered = [], current = null;

    function open(){
      pal.classList.remove('hidden'); showList();
      fetch('/api/commands').then(function (r){ return r.ok ? r.json() : { commands: [] }; })
        .then(function (d){ commands = d.commands || []; renderList(''); });
      setTimeout(function (){ search.value = ''; search.focus(); }, 30);
    }
    function close(){ pal.classList.add('hidden'); }
    function showList(){ runBox.classList.add('hidden'); newForm.classList.add('hidden'); list.classList.remove('hidden'); search.classList.remove('hidden'); }

    function renderList(q){
      q = (q || '').toLowerCase();
      filtered = commands.filter(function (c){ return !q || c.name.toLowerCase().indexOf(q) >= 0 || (c.description || '').toLowerCase().indexOf(q) >= 0; });
      list.innerHTML = filtered.length ? filtered.map(function (c, i){
        return '<div class="cmd-item' + (i === 0 ? ' sel' : '') + '" data-i="' + i + '">' +
          '<span class="cmd-badge ' + c.action + '">' + c.action + '</span>' +
          '<span class="cmd-name">' + escHtml(c.name) + '</span>' +
          '<span class="cmd-desc">' + escHtml(c.description || '') + '</span></div>';
      }).join('') : '<div class="cmd-empty">No commands match.</div>';
      list.querySelectorAll('.cmd-item').forEach(function (el){
        el.addEventListener('click', function (){ selectCmd(filtered[parseInt(el.getAttribute('data-i'), 10)]); });
      });
    }
    function selectCmd(c){
      if (!c) return;
      current = c;
      list.classList.add('hidden'); search.classList.add('hidden');
      runBox.classList.remove('hidden');
      runName.innerHTML = '<span class="cmd-badge ' + c.action + '">' + c.action + '</span> ' + escHtml(c.name);
      result.textContent = ''; input.value = '';
      setTimeout(function (){ input.focus(); }, 20);
    }
    function execute(){
      if (!current) return;
      var prompt = current.prompt.replace(/\{\{input\}\}/g, input.value);
      if (current.action === 'csuite'){
        result.textContent = 'Launching C-Suite…';
        fetch('/api/run', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ prompt: prompt }) })
          .then(function (r){ if (!r.ok) throw new Error('HTTP ' + r.status); close();
            var nav = document.getElementById('btn-nav-csuite'); if (nav) nav.click();
          }).catch(function (e){ result.textContent = '✗ ' + e.message; });
      } else {
        result.textContent = 'Running…';
        fetch('/api/generate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ prompt: prompt, use_retrieval: true }) })
          .then(function (r){ return r.json(); })
          .then(function (d){ result.textContent = d.response || d.error || '(no response)'; })
          .catch(function (e){ result.textContent = '✗ ' + e.message; });
      }
    }

    document.addEventListener('keydown', function (e){
      if ((e.ctrlKey || e.metaKey) && (e.key === 'k' || e.key === 'K')){ e.preventDefault(); pal.classList.contains('hidden') ? open() : close(); return; }
      if (e.key === 'Escape' && !pal.classList.contains('hidden')) close();
    });
    pal.addEventListener('click', function (e){ if (e.target === pal) close(); });
    search.addEventListener('input', function (){ renderList(search.value); });
    search.addEventListener('keydown', function (e){ if (e.key === 'Enter'){ e.preventDefault(); selectCmd(filtered[0]); } });
    input.addEventListener('keydown', function (e){ if (e.key === 'Enter'){ e.preventDefault(); execute(); } });
    execBtn.addEventListener('click', execute);
    backBtn.addEventListener('click', showList);

    newBtn.addEventListener('click', function (){ list.classList.add('hidden'); search.classList.add('hidden'); runBox.classList.add('hidden'); newForm.classList.remove('hidden'); nStatus.textContent = ''; });
    nCancel.addEventListener('click', showList);
    nSave.addEventListener('click', function (){
      var payload = { name: nName.value, description: nDesc.value, action: nAction.value, prompt: nPrompt.value };
      if (!payload.name.trim() || !payload.prompt.trim()){ nStatus.textContent = 'name and prompt required'; return; }
      nStatus.textContent = 'Saving…';
      fetch('/api/commands/create', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) })
        .then(function (r){ if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
        .then(function (){ nName.value = nDesc.value = nPrompt.value = ''; nStatus.textContent = '✓ Saved';
          fetch('/api/commands').then(function (r){ return r.json(); }).then(function (d){ commands = d.commands || []; showList(); renderList(''); });
        }).catch(function (e){ nStatus.textContent = '✗ ' + e.message; });
    });
  });
})();

/* ===== cycle61 Phase 4: diff-approve review (P6) ===== */
(function () {
  function ready(fn){ if (document.readyState !== 'loading') fn(); else document.addEventListener('DOMContentLoaded', fn); }
  ready(function () {
    var diffBtn = document.getElementById('library-diff-btn');
    var modal = document.getElementById('diff-modal');
    if (!diffBtn || !modal) return;
    var editor = document.getElementById('library-file-editor');
    var pre = document.getElementById('library-file-content');
    var badge = document.getElementById('library-file-path-badge');
    var editBtn = document.getElementById('library-edit-btn');
    var saveBtn = document.getElementById('library-save-btn');
    var cancelBtn = document.getElementById('library-cancel-btn');
    var diffPath = document.getElementById('diff-path');
    var diffSummary = document.getElementById('diff-summary');
    var diffView = document.getElementById('diff-view');
    var approveBtn = document.getElementById('diff-approve');
    var closeBtn = document.getElementById('diff-close');
    var diffStatus = document.getElementById('diff-status');

    function showDiffBtn(){ diffBtn.classList.remove('hidden'); }
    function hideDiffBtn(){ diffBtn.classList.add('hidden'); }
    if (editBtn) editBtn.addEventListener('click', showDiffBtn);
    if (saveBtn) saveBtn.addEventListener('click', hideDiffBtn);
    if (cancelBtn) cancelBtn.addEventListener('click', hideDiffBtn);
    document.addEventListener('click', function (e){ if (e.target.closest && e.target.closest('.library-tree-item')) setTimeout(hideDiffBtn, 60); });

    function renderDiff(text){
      if (!text){ diffView.innerHTML = '<span class="cmd-hint">No changes.</span>'; return; }
      diffView.innerHTML = text.split('\n').map(function (l){
        var cls = (l.indexOf('+') === 0 && l.indexOf('+++') !== 0) ? 'diff-add'
                : (l.indexOf('-') === 0 && l.indexOf('---') !== 0) ? 'diff-del'
                : (l.indexOf('@@') === 0) ? 'diff-hunk' : '';
        return '<span class="' + cls + '">' + escHtml(l) + '</span>';
      }).join('\n');
    }
    function curPath(){ var p = badge ? badge.textContent.trim() : ''; return (!p || p === 'No File Open') ? '' : p; }

    diffBtn.addEventListener('click', function (){
      var path = curPath(); if (!path) return;
      diffStatus.textContent = ''; diffPath.textContent = path; diffSummary.textContent = 'Computing…'; diffView.textContent = '';
      modal.classList.remove('hidden');
      fetch('/api/vault/propose', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path: path, content: editor.value }) })
        .then(function (r){ return r.json(); })
        .then(function (d){ diffSummary.textContent = d.unchanged ? 'No changes.' : ('+' + d.additions + '  −' + d.deletions); renderDiff(d.diff || ''); })
        .catch(function (e){ diffSummary.textContent = '✗ ' + e.message; });
    });
    closeBtn.addEventListener('click', function (){ modal.classList.add('hidden'); });
    modal.addEventListener('click', function (e){ if (e.target === modal) modal.classList.add('hidden'); });
    document.addEventListener('keydown', function (e){ if (e.key === 'Escape' && !modal.classList.contains('hidden')) modal.classList.add('hidden'); });

    approveBtn.addEventListener('click', function (){
      var path = curPath(); if (!path) return;
      diffStatus.textContent = 'Saving…';
      fetch('/api/vault/file', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path: path, content: editor.value }) })
        .then(function (r){ if (!r.ok) throw new Error('HTTP ' + r.status);
          if (pre){ pre.textContent = editor.value; pre.classList.remove('hidden'); }
          if (editor) editor.classList.add('hidden');
          if (editBtn) editBtn.classList.remove('hidden');
          if (saveBtn) saveBtn.classList.add('hidden');
          if (cancelBtn) cancelBtn.classList.add('hidden');
          hideDiffBtn(); modal.classList.add('hidden');
        }).catch(function (e){ diffStatus.textContent = '✗ ' + e.message; });
    });
  });
})();

/* ===== cycle61 Phase 5: deep research tab (vault) ===== */
(function () {
  function ready(fn){ if (document.readyState !== 'loading') fn(); else document.addEventListener('DOMContentLoaded', fn); }
  ready(function () {
    var navR = document.getElementById('btn-nav-research');
    var viewR = document.getElementById('view-research');
    if (!navR || !viewR) return;
    var others = ['btn-nav-csuite', 'btn-nav-pretrain', 'btn-nav-library'].map(function (id){ return document.getElementById(id); });
    function showResearch(){
      document.querySelectorAll('.view-tab').forEach(function (v){ v.classList.remove('active'); v.classList.add('hidden'); });
      viewR.classList.add('active'); viewR.classList.remove('hidden');
      others.forEach(function (b){ if (b) b.classList.remove('active'); });
      navR.classList.add('active');
    }
    navR.addEventListener('click', showResearch);
    others.forEach(function (b){ if (b) b.addEventListener('click', function (){ viewR.classList.add('hidden'); viewR.classList.remove('active'); navR.classList.remove('active'); }); });

    var form = document.getElementById('research-form');
    var qEl = document.getElementById('research-q');
    var srcEl = document.getElementById('research-source');
    var status = document.getElementById('research-status');
    var meta = document.getElementById('research-meta');
    var report = document.getElementById('research-report');
    var actions = document.getElementById('research-actions');
    var saveBtn = document.getElementById('research-save');
    var saveStatus = document.getElementById('research-save-status');
    var last = null;
    form.addEventListener('submit', function (e){
      e.preventDefault();
      var q = qEl.value.trim(); if (!q) return;
      var src = srcEl ? srcEl.value : 'vault';
      status.textContent = 'researching…'; report.textContent = ''; meta.textContent = ''; actions.classList.add('hidden'); saveStatus.textContent = '';
      fetch('/api/research', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question: q, source: src }) })
        .then(function (r){ return r.json(); })
        .then(function (d){
          if (d.error){ status.textContent = 'error'; report.textContent = '✗ ' + d.error; return; }
          last = d; report.textContent = d.report;
          var bits = [(d.sub_queries ? d.sub_queries.length : 0) + ' sub-queries'];
          if (d.hits && d.hits.length) bits.push(d.hits.length + ' passages');
          if (d.pages && d.pages.length) bits.push(d.pages.length + ' web sources');
          meta.textContent = bits.join(' · ');
          status.textContent = 'done'; actions.classList.remove('hidden');
        }).catch(function (e){ status.textContent = 'error'; report.textContent = '✗ ' + e.message; });
    });
    saveBtn.addEventListener('click', function (){
      if (!last) return; saveStatus.textContent = 'saving…';
      fetch('/api/vault/file', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path: last.suggested_path, content: last.report }) })
        .then(function (r){ if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
        .then(function (res){ saveStatus.textContent = '✓ saved ' + (res.path || last.suggested_path); })
        .catch(function (e){ saveStatus.textContent = '✗ ' + e.message; });
    });
  });
})();
