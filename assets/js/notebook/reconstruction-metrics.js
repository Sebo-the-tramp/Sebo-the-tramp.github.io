const metricsDemo = document.querySelector('#reconstruction-metrics');
const thresholdInput = metricsDemo.querySelector('#reconstruction-threshold');
const thresholdValue = metricsDemo.querySelector('#reconstruction-threshold-value');
const cropInput = metricsDemo.querySelector('#reconstruction-crop');
const scoreOutput = metricsDemo.querySelector('#reconstruction-scores');
const plot = metricsDemo.querySelector('canvas');
const context = plot.getContext('2d');

const reference = Array.from({ length: 31 }, (_, index) => ({
    x: 30 + index * 14,
    y: 80 - Math.sin(index / 5) * 32,
}));
const prediction = reference.map(({ x, y }, index) => ({
    x,
    y: y + 9 + Math.sin(index * 0.6) * 7,
}));

function matchesWithin(points, targets, distance) {
    const squaredThreshold = distance ** 2;
    return points.map(({ x, y }) => targets.some((target) => (
        (x - target.x) ** 2 + (y - target.y) ** 2 < squaredThreshold
    )));
}

function drawPoints(points, matches, predicted) {
    context.lineWidth = 2.5;
    context.strokeStyle = predicted ? '#25aeb9' : '#dd8149';

    for (const [index, { x, y }] of points.entries()) {
        context.globalAlpha = matches[index] ? 1 : 0.3;
        context.beginPath();
        if (predicted) {
            context.moveTo(x - 3.5, y);
            context.lineTo(x + 3.5, y);
            context.moveTo(x, y - 3.5);
            context.lineTo(x, y + 3.5);
        } else {
            context.arc(x, y, 4, 0, 2 * Math.PI);
        }
        context.stroke();
    }
    context.globalAlpha = 1;
}

function updateScores() {
    const distance = thresholdInput.valueAsNumber;
    const visiblePrediction = cropInput.checked ? prediction.slice(0, 16) : prediction;
    const predictedMatches = matchesWithin(visiblePrediction, reference, distance);
    const referenceMatches = matchesWithin(reference, visiblePrediction, distance);
    const precision = predictedMatches.filter(Boolean).length / predictedMatches.length;
    const recall = referenceMatches.filter(Boolean).length / referenceMatches.length;
    const fScore = precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall);
    const percent = new Intl.NumberFormat('en', { style: 'percent', maximumFractionDigits: 1 });

    thresholdValue.value = distance;
    scoreOutput.value = `Precision ${percent.format(precision)} · Recall ${percent.format(recall)} · F-score ${percent.format(fScore)}`;

    if (context) {
        context.clearRect(0, 0, plot.width, plot.height);
        drawPoints(reference, referenceMatches, false);
        drawPoints(visiblePrediction, predictedMatches, true);
    }
}

thresholdInput.addEventListener('input', updateScores);
cropInput.addEventListener('change', updateScores);
updateScores();
