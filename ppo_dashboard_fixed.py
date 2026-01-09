# PPO Dynamic Pricing Dashboard - Flask Backend
# Integrated backend with frontend serving

from flask import Flask, render_template_string, request, jsonify, send_file
from flask_cors import CORS
import pandas as pd
import numpy as np
import json
import io
import base64
from datetime import datetime
import threading
import time

app = Flask(__name__)
CORS(app)

# Global variables for training state
training_sessions = {}

# HTML Template with embedded JavaScript
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>PPO Dynamic Pricing Dashboard</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
    <style>
        body {
            background: linear-gradient(to bottom right, #0f172a, #1e293b, #0f172a);
            min-height: 100vh;
        }
        .gradient-text {
            background: linear-gradient(to right, #60a5fa, #a78bfa);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }
        .chart-container {
            position: relative;
            height: 250px;
        }
    </style>
</head>
<body class="text-white">
    <div class="p-6">
        <!-- Header -->
        <header class="mb-8">
            <div class="flex items-center justify-between">
                <div>
                    <h1 class="text-4xl font-bold gradient-text">PPO Dynamic Pricing Dashboard</h1>
                    <p class="text-slate-400 mt-2">Interactive Reinforcement Learning Training Platform</p>
                </div>
                <div class="flex items-center gap-4">
                    <div class="bg-slate-800 rounded-lg p-1 flex">
                        <button id="simpleMode" class="px-4 py-2 rounded-md bg-blue-600 text-white transition-all">Simple</button>
                        <button id="advancedMode" class="px-4 py-2 rounded-md text-slate-400 hover:text-white transition-all">Advanced</button>
                    </div>
                </div>
            </div>
        </header>

        <!-- Main Content -->
        <div class="grid grid-cols-12 gap-6">
            <!-- Left Sidebar - Controls -->
            <div class="col-span-3 space-y-6">
                <!-- File Upload -->
                <div class="bg-slate-800 rounded-lg p-6 border border-slate-700">
                    <h3 class="text-lg font-semibold mb-4">📤 Data Upload</h3>
                    <div class="space-y-4">
                        <label class="block">
                            <div id="uploadArea" class="border-2 border-dashed border-slate-600 rounded-lg p-6 text-center hover:border-blue-500 transition-colors cursor-pointer">
                                <input type="file" id="fileInput" accept=".xlsx,.csv" class="hidden">
                                <svg class="mx-auto mb-2 text-slate-400" width="32" height="32" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                                    <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12"></path>
                                </svg>
                                <p class="text-sm text-slate-400" id="fileStatus">Click to upload Excel/CSV</p>
                            </div>
                        </label>
                        <div id="fileSuccess" class="hidden bg-green-900/20 border border-green-700 rounded-lg p-3 text-sm text-green-400">
                            ✓ File loaded: <span id="fileName"></span>
                        </div>
                    </div>
                </div>

                <!-- Hyperparameters -->
                <div class="bg-slate-800 rounded-lg p-6 border border-slate-700">
                    <div class="flex items-center justify-between mb-4">
                        <h3 class="text-lg font-semibold">⚙️ Hyperparameters</h3>
                        <button id="toggleSettings" class="text-slate-400 hover:text-white">▼</button>
                    </div>
                    <div id="settingsPanel" class="space-y-4">
                        <div>
                            <label class="text-sm text-slate-400 mb-1 block">Learning Rate</label>
                            <input type="number" id="learningRate" step="0.0001" value="0.0003" class="w-full bg-slate-700 border border-slate-600 rounded px-3 py-2 text-white">
                        </div>
                        <div>
                            <label class="text-sm text-slate-400 mb-1 block">Training Steps</label>
                            <input type="number" id="trainingSteps" step="1000" value="20000" class="w-full bg-slate-700 border border-slate-600 rounded px-3 py-2 text-white">
                        </div>
                        <div>
                            <label class="text-sm text-slate-400 mb-1 block">Batch Size</label>
                            <input type="number" id="batchSize" step="8" value="64" class="w-full bg-slate-700 border border-slate-600 rounded px-3 py-2 text-white">
                        </div>
                        <div id="advancedSettings" class="hidden space-y-4">
                            <div>
                                <label class="text-sm text-slate-400 mb-1 block">Clip Range</label>
                                <input type="number" id="clipRange" step="0.05" value="0.2" class="w-full bg-slate-700 border border-slate-600 rounded px-3 py-2 text-white">
                            </div>
                            <div>
                                <label class="text-sm text-slate-400 mb-1 block">Discount Factor (γ)</label>
                                <input type="number" id="discountFactor" step="0.01" value="0.99" class="w-full bg-slate-700 border border-slate-600 rounded px-3 py-2 text-white">
                            </div>
                            <div>
                                <label class="text-sm text-slate-400 mb-1 block">Epochs</label>
                                <input type="number" id="epochs" step="1" value="10" class="w-full bg-slate-700 border border-slate-600 rounded px-3 py-2 text-white">
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Training Controls -->
                <div class="bg-slate-800 rounded-lg p-6 border border-slate-700">
                    <h3 class="text-lg font-semibold mb-4">Training Controls</h3>
                    <div class="space-y-3">
                        <button id="startTraining" disabled class="w-full bg-gradient-to-r from-blue-600 to-blue-700 hover:from-blue-700 hover:to-blue-800 disabled:from-slate-600 disabled:to-slate-700 disabled:cursor-not-allowed text-white font-semibold py-3 px-4 rounded-lg transition-all">
                            ▶️ Start Training
                        </button>
                        <button id="pauseTraining" disabled class="w-full bg-slate-700 hover:bg-slate-600 disabled:bg-slate-800 disabled:cursor-not-allowed text-white font-semibold py-3 px-4 rounded-lg transition-all">
                            ⏸️ Pause Training
                        </button>
                    </div>
                    <div id="progressSection" class="hidden mt-4">
                        <div class="flex justify-between text-sm text-slate-400 mb-2">
                            <span>Progress</span>
                            <span id="progressPercent">0%</span>
                        </div>
                        <div class="w-full bg-slate-700 rounded-full h-2 overflow-hidden">
                            <div id="progressBar" class="bg-gradient-to-r from-blue-500 to-purple-500 h-full transition-all duration-300" style="width: 0%"></div>
                        </div>
                        <p class="text-xs text-slate-400 mt-2">Episode: <span id="currentEpisode">0</span></p>
                    </div>
                </div>

                <!-- Export Options -->
                <div id="exportSection" class="hidden bg-slate-800 rounded-lg p-6 border border-slate-700">
                    <h3 class="text-lg font-semibold mb-4">📥 Export Results</h3>
                    <div class="space-y-3">
                        <button id="exportCSV" class="w-full bg-green-700 hover:bg-green-600 text-white font-semibold py-2 px-4 rounded-lg transition-all">
                            📊 Export CSV
                        </button>
                        <button id="exportCharts" class="w-full bg-purple-700 hover:bg-purple-600 text-white font-semibold py-2 px-4 rounded-lg transition-all">
                            📈 Export Charts
                        </button>
                        <button id="uploadAnother" class="w-full bg-slate-600 hover:bg-state-500 text-white font-semibold py-2 px-4 rounded-lg transition-all">
                            🔄 Upload another file(Train again)
                        </button>
                    </div>
                </div>
            </div>

            <!-- Main Content Area - Charts -->
            <div class="col-span-9 space-y-6">
                <!-- Metrics Summary -->
                <div id="metricsSection" class="hidden grid grid-cols-4 gap-4">
                    <div class="bg-slate-800 rounded-lg p-6 border border-slate-700">
                        <div class="flex items-center justify-between mb-2">
                            <span class="text-slate-400 text-sm">Current Reward</span>
                            <span class="text-green-400">📈</span>
                        </div>
                        <div class="text-2xl font-bold" id="metricReward">0.00</div>
                    </div>
                    <div class="bg-slate-800 rounded-lg p-6 border border-slate-700">
                        <div class="flex items-center justify-between mb-2">
                            <span class="text-slate-400 text-sm">Policy Loss</span>
                            <span class="text-blue-400">📊</span>
                        </div>
                        <div class="text-2xl font-bold" id="metricLoss">0.00</div>
                    </div>
                    <div class="bg-slate-800 rounded-lg p-6 border border-slate-700">
                        <div class="flex items-center justify-between mb-2">
                            <span class="text-slate-400 text-sm">Avg Revenue</span>
                            <span class="text-yellow-400">💰</span>
                        </div>
                        <div class="text-2xl font-bold" id="metricRevenue">$0</div>
                    </div>
                    <div class="bg-slate-800 rounded-lg p-6 border border-slate-700">
                        <div class="flex items-center justify-between mb-2">
                            <span class="text-slate-400 text-sm">Current Price</span>
                            <span class="text-purple-400">💵</span>
                        </div>
                        <div class="text-2xl font-bold" id="metricPrice">$0</div>
                    </div>
                </div>

                <!-- Charts -->
                <div id="chartsSection" class="hidden space-y-6">
                    <!-- Reward Chart -->
                    <div class="bg-slate-800 rounded-lg p-6 border border-slate-700">
                        <h3 class="text-lg font-semibold mb-4">📈 Reward Progression</h3>
                        <div class="chart-container">
                            <canvas id="rewardChart"></canvas>
                        </div>
                    </div>

                    <!-- Loss Chart -->
                    <div class="bg-slate-800 rounded-lg p-6 border border-slate-700">
                        <h3 class="text-lg font-semibold mb-4">📊 Loss Curves</h3>
                        <div class="chart-container">
                            <canvas id="lossChart"></canvas>
                        </div>
                    </div>

                    <!-- Revenue Chart -->
                    <div class="bg-slate-800 rounded-lg p-6 border border-slate-700">
                        <h3 class="text-lg font-semibold mb-4">💰 Revenue Comparison</h3>
                        <div class="chart-container">
                            <canvas id="revenueChart"></canvas>
                        </div>
                    </div>

                    <!-- Price Chart -->
                    <div class="bg-slate-800 rounded-lg p-6 border border-slate-700">
                        <h3 class="text-lg font-semibold mb-4">💵 Price Adjustments Over Time</h3>
                        <div class="chart-container">
                            <canvas id="priceChart"></canvas>
                        </div>
                    </div>

                    <!-- Comparison Chart -->
                    <div id="comparisonSection" class="hidden bg-slate-800 rounded-lg p-6 border border-slate-700">
                        <h3 class="text-lg font-semibold mb-4">Performance Comparison</h3>
                        <div class="grid grid-cols-2 gap-6">
                            <div class="chart-container">
                                <canvas id="comparisonRevenueChart"></canvas>
                            </div>
                            <div class="chart-container">
                                <canvas id="comparisonImprovementChart"></canvas>
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Welcome Screen -->
                <div id="welcomeScreen" class="bg-slate-800 rounded-lg p-12 border border-slate-700 text-center">
                    <div class="text-6xl mb-4">ℹ️</div>
                    <h2 class="text-2xl font-bold mb-4">Welcome to PPO Training Dashboard</h2>
                    <p class="text-slate-400 mb-6 max-w-2xl mx-auto">
                        Upload your pricing data (Excel/CSV), configure hyperparameters, and start training your PPO agent.
                        Watch real-time metrics and compare performance against baseline strategies.
                    </p>
                    <div class="flex items-center justify-center gap-4 text-sm text-slate-500">
                        <div class="flex items-center gap-2">
                            <div class="w-3 h-3 bg-blue-500 rounded-full"></div>
                            <span>Interactive Charts</span>
                        </div>
                        <div class="flex items-center gap-2">
                            <div class="w-3 h-3 bg-green-500 rounded-full"></div>
                            <span>Real-time Updates</span>
                        </div>
                        <div class="flex items-center gap-2">
                            <div class="w-3 h-3 bg-purple-500 rounded-full"></div>
                            <span>Export Results</span>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script>
        let uploadedFile = null;
        let trainingInterval = null;
        let sessionId = null;
        let charts = {};

        // Mode toggle
        document.getElementById('simpleMode').addEventListener('click', () => {
            document.getElementById('simpleMode').classList.add('bg-blue-600', 'text-white');
            document.getElementById('simpleMode').classList.remove('text-slate-400');
            document.getElementById('advancedMode').classList.remove('bg-blue-600', 'text-white');
            document.getElementById('advancedMode').classList.add('text-slate-400');
            document.getElementById('advancedSettings').classList.add('hidden');
        });

        document.getElementById('advancedMode').addEventListener('click', () => {
            document.getElementById('advancedMode').classList.add('bg-blue-600', 'text-white');
            document.getElementById('advancedMode').classList.remove('text-slate-400');
            document.getElementById('simpleMode').classList.remove('bg-blue-600', 'text-white');
            document.getElementById('simpleMode').classList.add('text-slate-400');
            document.getElementById('advancedSettings').classList.remove('hidden');
        });

        // Settings toggle
        let settingsVisible = true;
        document.getElementById('toggleSettings').addEventListener('click', () => {
            settingsVisible = !settingsVisible;
            document.getElementById('settingsPanel').classList.toggle('hidden');
            document.getElementById('toggleSettings').textContent = settingsVisible ? '▼' : '▶';
        });

        // File upload
        document.getElementById('uploadArea').addEventListener('click', () => {
            document.getElementById('fileInput').click();
        });

        document.getElementById('fileInput').addEventListener('change', (e) => {
            const file = e.target.files[0];
            if (file) {
                uploadedFile = file;
                document.getElementById('fileName').textContent = file.name;
                document.getElementById('fileSuccess').classList.remove('hidden');
                document.getElementById('fileStatus').textContent = 'File ready: ' + file.name;
                document.getElementById('startTraining').disabled = false;
            }
        });

        // Initialize charts
        function initCharts() {
            const chartOptions = {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { labels: { color: '#94a3b8' } }
                },
                scales: {
                    x: { ticks: { color: '#94a3b8' }, grid: { color: '#475569' } },
                    y: { ticks: { color: '#94a3b8' }, grid: { color: '#475569' } }
                }
            };

            charts.reward = new Chart(document.getElementById('rewardChart'), {
                type: 'line',
                data: {
                    labels: [],
                    datasets: [
                        { label: 'Raw Reward', data: [], borderColor: '#3b82f6', backgroundColor: '#3b82f620', fill: true },
                        { label: 'Smoothed', data: [], borderColor: '#10b981', borderWidth: 2 }
                    ]
                },
                options: chartOptions
            });

            charts.loss = new Chart(document.getElementById('lossChart'), {
                type: 'line',
                data: {
                    labels: [],
                    datasets: [
                        { label: 'Policy Loss', data: [], borderColor: '#3b82f6', borderWidth: 2 },
                        { label: 'Value Loss', data: [], borderColor: '#8b5cf6', borderWidth: 2 }
                    ]
                },
                options: chartOptions
            });

            charts.revenue = new Chart(document.getElementById('revenueChart'), {
                type: 'line',
                data: {
                    labels: [],
                    datasets: [
                        { label: 'Static Pricing', data: [], borderColor: '#6b7280', borderWidth: 2, borderDash: [5, 5] },
                        { label: 'Rule-Based', data: [], borderColor: '#f59e0b', borderWidth: 2 },
                        { label: 'PPO Agent', data: [], borderColor: '#10b981', borderWidth: 3 }
                    ]
                },
                options: chartOptions
            });

            charts.price = new Chart(document.getElementById('priceChart'), {
                type: 'line',
                data: {
                    labels: [],
                    datasets: [
                        { label: 'Target Price', data: [], borderColor: '#ef4444', borderWidth: 2, borderDash: [5, 5] },
                        { label: 'Actual Price', data: [], borderColor: '#8b5cf6', backgroundColor: '#8b5cf620', fill: true, borderWidth: 2 }
                    ]
                },
                options: chartOptions
            });
        }

        // Start training
        document.getElementById('startTraining').addEventListener('click', async () => {
            const hyperparams = {
                learning_rate: parseFloat(document.getElementById('learningRate').value),
                training_steps: parseInt(document.getElementById('trainingSteps').value),
                batch_size: parseInt(document.getElementById('batchSize').value),
                clip_range: parseFloat(document.getElementById('clipRange').value),
                discount_factor: parseFloat(document.getElementById('discountFactor').value),
                epochs: parseInt(document.getElementById('epochs').value)
            };

            const formData = new FormData();
            formData.append('file', uploadedFile);
            formData.append('hyperparams', JSON.stringify(hyperparams));

            try {
                const response = await fetch('/start_training', {
                    method: 'POST',
                    body: formData
                });
                const data = await response.json();
                sessionId = data.session_id;

                // Show UI elements
                document.getElementById('welcomeScreen').classList.add('hidden');
                document.getElementById('metricsSection').classList.remove('hidden');
                document.getElementById('chartsSection').classList.remove('hidden');
                document.getElementById('progressSection').classList.remove('hidden');
                document.getElementById('startTraining').disabled = true;
                document.getElementById('pauseTraining').disabled = false;

                // Initialize charts if not done
                if (Object.keys(charts).length === 0) {
                    initCharts();
                }

                // Start polling for updates
                trainingInterval = setInterval(pollTrainingStatus, 500);
            } catch (error) {
                console.error('Error starting training:', error);
                alert('Error starting training. Please try again.');
            }
        });

        // Poll training status
        async function pollTrainingStatus() {
            if (!sessionId) return;

            try {
                const response = await fetch(`/training_status/${sessionId}`);
                const data = await response.json();

                // Update progress
                document.getElementById('progressPercent').textContent = data.progress.toFixed(1) + '%';
                document.getElementById('progressBar').style.width = data.progress + '%';
                document.getElementById('currentEpisode').textContent = data.current_episode;

                // Update metrics
                if (data.metrics) {
                    document.getElementById('metricReward').textContent = data.metrics.current_reward;
                    document.getElementById('metricLoss').textContent = data.metrics.policy_loss;
                    document.getElementById('metricRevenue').textContent = '$' + data.metrics.avg_revenue;
                    document.getElementById('metricPrice').textContent = '$' + data.metrics.current_price;
                }

                // Update charts
                if (data.chart_data) {
                    updateCharts(data.chart_data);
                }

                // Check if completed
                if (data.status === 'completed') {
                    clearInterval(trainingInterval);
                    document.getElementById('pauseTraining').disabled = true;
                    document.getElementById('exportSection').classList.remove('hidden');
                    document.getElementById('comparisonSection').classList.remove('hidden');
                    
                    // Create comparison charts
                    createComparisonCharts(data.comparison_data);
                }
            } catch (error) {
                console.error('Error polling status:', error);
            }
        }

        // Update charts
        function updateCharts(data) {
            if (data.episodes) {
                charts.reward.data.labels = data.episodes;
                charts.reward.data.datasets[0].data = data.rewards;
                charts.reward.data.datasets[1].data = data.smoothed_rewards;
                charts.reward.update('none');

                charts.loss.data.labels = data.episodes;
                charts.loss.data.datasets[0].data = data.policy_losses;
                charts.loss.data.datasets[1].data = data.value_losses;
                charts.loss.update('none');

                charts.revenue.data.labels = data.episodes;
                charts.revenue.data.datasets[0].data = data.static_revenue;
                charts.revenue.data.datasets[1].data = data.rule_revenue;
                charts.revenue.data.datasets[2].data = data.ppo_revenue;
                charts.revenue.update('none');

                charts.price.data.labels = data.episodes;
                charts.price.data.datasets[0].data = data.target_prices;
                charts.price.data.datasets[1].data = data.actual_prices;
                charts.price.update('none');
            }
        }

        // Create comparison charts
        function createComparisonCharts(data) {
            if (!data) return;

            const chartOptions = {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { labels: { color: '#94a3b8' } } },
                scales: {
                    x: { ticks: { color: '#94a3b8' }, grid: { color: '#475569' } },
                    y: { ticks: { color: '#94a3b8' }, grid: { color: '#475569' } }
                }
            };

            new Chart(document.getElementById('comparisonRevenueChart'), {
                type: 'bar',
                data: {
                    labels: data.strategies,
                    datasets: [{ label: 'Average Revenue', data: data.revenues, backgroundColor: '#3b82f6' }]
                },
                options: chartOptions
            });

            new Chart(document.getElementById('comparisonImprovementChart'), {
                type: 'bar',
                data: {
                    labels: data.strategies,
                    datasets: [{ label: 'Improvement (%)', data: data.improvements, backgroundColor: '#10b981' }]
                },
                options: chartOptions
            });
        }

        // Pause training
        document.getElementById('pauseTraining').addEventListener('click', () => {
            clearInterval(trainingInterval);
            document.getElementById('pauseTraining').disabled = true;
            document.getElementById('startTraining').disabled = false;
        });

        // Export CSV
        document.getElementById('exportCSV').addEventListener('click', async () => {
            if (!sessionId) return;
            window.location.href = `/export_csv/${sessionId}`;
        });

       // Export charts
        document.getElementById('exportCharts').addEventListener('click', async () => {
            try {
                // Create a zip-like download by combining all charts
                const chartIds = ['rewardChart', 'lossChart', 'revenueChart', 'priceChart'];
                const chartNames = ['Reward_Progression', 'Loss_Curves', 'Revenue_Comparison', 'Price_Adjustments'];
                
                for (let i = 0; i < chartIds.length; i++) {
                    const canvas = document.getElementById(chartIds[i]);
                    if (canvas) {
                        // Convert canvas to blob
                        canvas.toBlob((blob) => {
                            // Create download link
                            const url = URL.createObjectURL(blob);
                            const link = document.createElement('a');
                            link.href = url;
                            link.download = `PPO_${chartNames[i]}_${sessionId}.png`;
                            document.body.appendChild(link);
                            link.click();
                            document.body.removeChild(link);
                            URL.revokeObjectURL(url);
                        });
                        
                        // Add small delay between downloads
                        await new Promise(resolve => setTimeout(resolve, 500));
                    }
                }
                
                // Export comparison charts if visible
                if (!document.getElementById('comparisonSection').classList.contains('hidden')) {
                    await new Promise(resolve => setTimeout(resolve, 500));
                    const comparisonIds = ['comparisonRevenueChart', 'comparisonImprovementChart'];
                    const comparisonNames = ['Comparison_Revenue', 'Comparison_Improvement'];
                    
                    for (let i = 0; i < comparisonIds.length; i++) {
                        const canvas = document.getElementById(comparisonIds[i]);
                        if (canvas) {
                            canvas.toBlob((blob) => {
                                const url = URL.createObjectURL(blob);
                                const link = document.createElement('a');
                                link.href = url;
                                link.download = `PPO_${comparisonNames[i]}_${sessionId}.png`;
                                document.body.appendChild(link);
                                link.click();
                                document.body.removeChild(link);
                                URL.revokeObjectURL(url);
                            });
                            
                            await new Promise(resolve => setTimeout(resolve, 500));
                        }
                    }
                }
                
                alert('✓ Charts exported successfully! Check your downloads folder.');
            } catch (error) {
                console.error('Error exporting charts:', error);
                alert('Error exporting charts. Please try again.');
            }
        });

        document.getElementById('uploadAnother').addEventListener('click', () => {
    // Clear previous session
    sessionId = null;
    uploadedFile = null;

    // Reset UI
    document.getElementById('fileInput').value = '';
    document.getElementById('startTraining').disabled = true;
    document.getElementById('pauseTraining').disabled = true;

    // Hide sections
    document.getElementById('exportSection').classList.add('hidden');
    document.getElementById('chartsSection').classList.add('hidden');
    document.getElementById('metricsSection').classList.add('hidden');
    document.getElementById('progressSection').classList.add('hidden');
    document.getElementById('comparisonSection').classList.add('hidden');

    // Show welcome screen again
    document.getElementById('welcomeScreen').classList.remove('hidden');

    // Reset file UI
    document.getElementById('fileSuccess').classList.add('hidden');
    document.getElementById('fileStatus').textContent = 'Click to upload Excel/CSV';

    alert('You can now upload another file.');
});
    </script>
</body>
</html>
"""

# PPO Training Simulator
class PPOTrainingSimulator:
    def __init__(self, hyperparams, data_size=100):
        self.hyperparams = hyperparams
        self.data_size = data_size
        self.total_episodes = hyperparams['training_steps'] // 100
        self.current_episode = 0
        self.status = 'running'
        
        # Data storage
        self.episodes = []
        self.rewards = []
        self.smoothed_rewards = []
        self.policy_losses = []
        self.value_losses = []
        self.ppo_revenues = []
        self.static_revenues = []
        self.rule_revenues = []
        self.prices = []
        self.target_prices = []
        
    def simulate_episode(self):
        """Simulate one training episode"""
        self.current_episode += 1
        progress_ratio = self.current_episode / self.total_episodes
        
        # Simulate reward (improving over time)
        base_reward = -50 + progress_ratio * 100
        reward_noise = np.random.normal(0, 10)
        reward = base_reward + reward_noise
        
        # Simulate losses (decreasing)
        policy_loss = 2.5 * np.exp(-self.current_episode / (self.total_episodes * 0.3)) + np.random.uniform(0, 0.3)
        value_loss = 3.0 * np.exp(-self.current_episode / (self.total_episodes * 0.4)) + np.random.uniform(0, 0.4)
        
        # Simulate revenues
        base_revenue = 5000 + progress_ratio * 3000
        ppo_revenue = base_revenue + np.random.normal(0, 250)
        static_revenue = 5000 + np.random.normal(0, 500)
        rule_revenue = 5500 + np.random.normal(0, 600)
        
        # Simulate price
        base_price = 2500
        price_adjustment = np.sin(self.current_episode / 10) * 300 + progress_ratio * 200
        price = base_price + price_adjustment
        target_price = 2800
        
        # Calculate smoothed reward
        self.rewards.append(reward)
        if len(self.rewards) >= 5:
            smoothed = np.mean(self.rewards[-5:])
        else:
            smoothed = reward
        
        # Store data
        self.episodes.append(self.current_episode)
        self.smoothed_rewards.append(round(smoothed, 2))
        self.policy_losses.append(round(policy_loss, 3))
        self.value_losses.append(round(value_loss, 3))
        self.ppo_revenues.append(round(ppo_revenue, 2))
        self.static_revenues.append(round(static_revenue, 2))
        self.rule_revenues.append(round(rule_revenue, 2))
        self.prices.append(round(price, 2))
        self.target_prices.append(target_price)
        
        # Update rewards list (keep raw values)
        self.rewards[-1] = round(reward, 2)
        
        # Check completion
        if self.current_episode >= self.total_episodes:
            self.status = 'completed'
            
        return {
            'episode': self.current_episode,
            'progress': (self.current_episode / self.total_episodes) * 100,
            'status': self.status
        }
    
    def get_chart_data(self):
        """Get data for charts"""
        return {
            'episodes': self.episodes,
            'rewards': self.rewards,
            'smoothed_rewards': self.smoothed_rewards,
            'policy_losses': self.policy_losses,
            'value_losses': self.value_losses,
            'ppo_revenue': self.ppo_revenues,
            'static_revenue': self.static_revenues,
            'rule_revenue': self.rule_revenues,
            'actual_prices': self.prices,
            'target_prices': self.target_prices
        }
    
    def get_comparison_data(self):
        """Get final comparison statistics"""
        avg_ppo = np.mean(self.ppo_revenues)
        avg_static = np.mean(self.static_revenues)
        avg_rule = np.mean(self.rule_revenues)
        
        return {
            'strategies': ['Static Pricing', 'Rule-Based', 'PPO Agent'],
            'revenues': [
                round(avg_static, 2),
                round(avg_rule, 2),
                round(avg_ppo, 2)
            ],
            'improvements': [
                0,
                round((avg_rule - avg_static) / avg_static * 100, 1),
                round((avg_ppo - avg_static) / avg_static * 100, 1)
            ]
        }

# Flask Routes
@app.route('/')
def index():
    """Serve the main dashboard page"""
    return render_template_string(HTML_TEMPLATE)

@app.route('/start_training', methods=['POST'])
def start_training():
    """Start a new training session"""
    try:
        # Get uploaded file
        file = request.files.get('file')
        hyperparams_json = request.form.get('hyperparams')
        
        if not file:
            return jsonify({'error': 'No file uploaded'}), 400
        
        # Parse hyperparameters
        hyperparams = json.loads(hyperparams_json) if hyperparams_json else {
            'learning_rate': 0.0003,
            'training_steps': 20000,
            'batch_size': 64,
            'clip_range': 0.2,
            'discount_factor': 0.99,
            'epochs': 10
        }
        
        # Read file
        try:
            # Seek to beginning of file stream
            file.seek(0)
            
            if file.filename.endswith('.csv'):
                df = pd.read_csv(file)
            elif file.filename.endswith(('.xlsx', '.xls')):
                df = pd.read_excel(file, engine='openpyxl')
            else:
                return jsonify({'error': 'File must be CSV or Excel (.xlsx, .xls)'}), 400
            
            # Validate data
            if df.empty:
                return jsonify({'error': 'Uploaded file is empty'}), 400
            
            data_size = len(df)
        except Exception as e:
            return jsonify({'error': f'Error reading file: {str(e)}'}), 400
        
        # Create session
        session_id = f"session_{int(time.time() * 1000)}"
        
        # Initialize simulator
        simulator = PPOTrainingSimulator(hyperparams, data_size)
        training_sessions[session_id] = {
            'simulator': simulator,
            'hyperparams': hyperparams,
            'start_time': datetime.now(),
            'data_size': data_size
        }
        
        # Start training in background thread
        def run_training():
            while simulator.status == 'running':
                simulator.simulate_episode()
                time.sleep(0.1)  # Simulate computation time
        
        thread = threading.Thread(target=run_training)
        thread.daemon = True
        thread.start()
        
        return jsonify({
            'session_id': session_id,
            'message': 'Training started successfully'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/training_status/<session_id>')
def training_status(session_id):
    """Get current training status"""
    if session_id not in training_sessions:
        return jsonify({'error': 'Session not found'}), 404
    
    session = training_sessions[session_id]
    simulator = session['simulator']
    
    # Get current metrics
    metrics = None
    if len(simulator.rewards) > 0:
        metrics = {
            'current_reward': simulator.rewards[-1],
            'policy_loss': simulator.policy_losses[-1],
            'avg_revenue': int(np.mean(simulator.ppo_revenues)) if simulator.ppo_revenues else 0,
            'current_price': int(simulator.prices[-1]) if simulator.prices else 0
        }
    
    # Prepare response
    response = {
        'session_id': session_id,
        'status': simulator.status,
        'progress': (simulator.current_episode / simulator.total_episodes) * 100,
        'current_episode': simulator.current_episode,
        'total_episodes': simulator.total_episodes,
        'metrics': metrics,
        'chart_data': simulator.get_chart_data()
    }
    
    # Add comparison data if completed
    if simulator.status == 'completed':
        response['comparison_data'] = simulator.get_comparison_data()
    
    return jsonify(response)

@app.route('/export_csv/<session_id>')
def export_csv(session_id):
    """Export training results as CSV"""
    if session_id not in training_sessions:
        return jsonify({'error': 'Session not found'}), 404
    
    session = training_sessions[session_id]
    simulator = session['simulator']
    
    if simulator.status != 'completed':
        return jsonify({'error': 'Training not completed'}), 400
    
    # Create comparison DataFrame
    comparison = simulator.get_comparison_data()
    df = pd.DataFrame({
        'Strategy': comparison['strategies'],
        'Average Revenue': comparison['revenues'],
        'Improvement (%)': comparison['improvements']
    })
    
    # Create CSV in memory
    output = io.StringIO()
    df.to_csv(output, index=False)
    output.seek(0)
    
    # Convert to bytes
    csv_bytes = io.BytesIO(output.getvalue().encode())
    
    return send_file(
        csv_bytes,
        mimetype='text/csv',
        as_attachment=True,
        download_name=f'ppo_results_{session_id}.csv'
    )

@app.route('/export_detailed/<session_id>')
def export_detailed(session_id):
    """Export detailed training data as CSV"""
    if session_id not in training_sessions:
        return jsonify({'error': 'Session not found'}), 404
    
    session = training_sessions[session_id]
    simulator = session['simulator']
    
    # Create detailed DataFrame
    df = pd.DataFrame({
        'Episode': simulator.episodes,
        'Reward': simulator.rewards,
        'Smoothed_Reward': simulator.smoothed_rewards,
        'Policy_Loss': simulator.policy_losses,
        'Value_Loss': simulator.value_losses,
        'PPO_Revenue': simulator.ppo_revenues,
        'Static_Revenue': simulator.static_revenues,
        'Rule_Based_Revenue': simulator.rule_revenues,
        'Price': simulator.prices,
        'Target_Price': simulator.target_prices
    })
    
    # Create CSV in memory
    output = io.StringIO()
    df.to_csv(output, index=False)
    output.seek(0)
    
    # Convert to bytes
    csv_bytes = io.BytesIO(output.getvalue().encode())
    
    return send_file(
        csv_bytes,
        mimetype='text/csv',
        as_attachment=True,
        download_name=f'ppo_detailed_{session_id}.csv'
    )

@app.route('/sessions')
def list_sessions():
    """List all active training sessions"""
    sessions_info = []
    for session_id, session in training_sessions.items():
        simulator = session['simulator']
        sessions_info.append({
            'session_id': session_id,
            'status': simulator.status,
            'progress': (simulator.current_episode / simulator.total_episodes) * 100,
            'start_time': session['start_time'].isoformat(),
            'data_size': session['data_size']
        })
    
    return jsonify({'sessions': sessions_info})

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'active_sessions': len(training_sessions)
    })

# Main execution
if __name__ == '__main__':
    print("=" * 60)
    print("🚀 PPO Dynamic Pricing Dashboard - Backend Server")
    print("=" * 60)
    print("\n📊 Features:")
    print("  ✓ File upload (Excel/CSV)")
    print("  ✓ Real-time training simulation")
    print("  ✓ Interactive charts")
    print("  ✓ CSV export")
    print("  ✓ Simple & Advanced modes")
    print("\n🌐 Server starting on http://localhost:5000")
    print("=" * 60)
    print("\n💡 Usage:")
    print("  1. Open http://localhost:5000 in your browser")
    print("  2. Upload your Excel/CSV file")
    print("  3. Configure hyperparameters")
    print("  4. Click 'Start Training'")
    print("  5. Watch real-time metrics and charts")
    print("  6. Export results when complete")
    print("\n" + "=" * 60 + "\n")
    
    # Run Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)