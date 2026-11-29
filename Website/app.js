// ======================================================
// PCBVISION AI — APP.JS
// Frontend logic for PCB defect detection
// ======================================================


// ======================================================
// DOM ELEMENTS
// ======================================================

const imageInput = document.getElementById("imageInput");
const uploadZone = document.getElementById("uploadZone");
const uploadContent = document.getElementById("uploadContent");

const previewContainer = document.getElementById("previewContainer");
const previewImage = document.getElementById("previewImage");

const fileInfo = document.getElementById("fileInfo");
const fileName = document.getElementById("fileName");
const fileSize = document.getElementById("fileSize");

const removeImageButton = document.getElementById("removeImage");
const analyzeButton = document.getElementById("analyzeButton");

const emptyResult = document.getElementById("emptyResult");
const resultImage = document.getElementById("resultImage");
const resultFooter = document.getElementById("resultFooter");

const resultIndicator = document.getElementById("resultIndicator");
const bestModelName = document.getElementById("bestModelName");

const metricsSection = document.getElementById("metricsSection");
const comparisonSection = document.getElementById("comparisonSection");

const toast = document.getElementById("toast");

const confidenceGauge = document.getElementById("confidenceGauge");
const confidenceProgress = document.getElementById("confidenceProgress");

const zoomImageButton = document.getElementById("zoomImageButton");
const downloadImageButton = document.getElementById("downloadImageButton");

const imageViewer = document.getElementById("imageViewer");
const zoomedImage = document.getElementById("zoomedImage");
const viewerStage = document.getElementById("viewerStage");
const viewerImageWrapper = document.getElementById("viewerImageWrapper");

const zoomInButton = document.getElementById("zoomIn");
const zoomOutButton = document.getElementById("zoomOut");
const zoomLevel = document.getElementById("zoomLevel");
const fitImageButton = document.getElementById("fitImage");
const viewerDownloadButton = document.getElementById("viewerDownload");
const closeViewerButton = document.getElementById("closeViewer");


// ======================================================
// STATE
// ======================================================

let selectedFile = null;
let toastTimeout = null;
let previewObjectURL = null;

let isAnalyzing = false;

let currentZoom = 1;
let minZoom = 0.25;
let maxZoom = 5;

let translateX = 0;
let translateY = 0;

let isDragging = false;
let dragStartX = 0;
let dragStartY = 0;

let lastPointerX = 0;
let lastPointerY = 0;


// ======================================================
// HELPERS
// ======================================================

function getElement(id) {
    return document.getElementById(id);
}


function safeNumber(value, fallback = 0) {
    const number = Number(value);

    return Number.isFinite(number)
        ? number
        : fallback;
}


function clamp(value, min, max) {
    return Math.min(Math.max(value, min), max);
}


function normalizeConfidence(value) {
    let confidence = safeNumber(value);

    // Convert decimal confidence to percentage.
    if (confidence > 0 && confidence <= 1) {
        confidence *= 100;
    }

    return clamp(confidence, 0, 100);
}


function formatFileSize(bytes) {
    if (bytes < 1024) {
        return `${bytes} B`;
    }

    if (bytes < 1024 * 1024) {
        return `${(bytes / 1024).toFixed(1)} KB`;
    }

    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}


// ======================================================
// TOAST NOTIFICATION
// ======================================================

function showToast(message) {
    if (!toast) {
        console.log(message);
        return;
    }

    toast.textContent = message;
    toast.classList.add("show");

    clearTimeout(toastTimeout);

    toastTimeout = setTimeout(() => {
        toast.classList.remove("show");
    }, 3500);
}


// ======================================================
// IMAGE VALIDATION
// ======================================================

function validateImage(file) {
    const allowedTypes = [
        "image/png",
        "image/jpeg",
        "image/webp"
    ];

    if (!file) {
        showToast("Please select an image.");
        return false;
    }

    if (!allowedTypes.includes(file.type)) {
        showToast("Please upload a PNG, JPG or WEBP image.");
        return false;
    }

    const maxSize = 12 * 1024 * 1024;

    if (file.size > maxSize) {
        showToast("Image size must be below 12 MB.");
        return false;
    }

    return true;
}


// ======================================================
// IMAGE SELECTION
// ======================================================

uploadZone.addEventListener("click", (event) => {
    if (
        event.target.closest("#removeImage") ||
        event.target.closest("button")
    ) {
        return;
    }

    if (!isAnalyzing) {
        imageInput.click();
    }
});


imageInput.addEventListener("change", () => {
    const file = imageInput.files[0];

    if (file) {
        handleImage(file);
    }
});


function handleImage(file) {
    if (!validateImage(file)) {
        imageInput.value = "";
        return;
    }

    selectedFile = file;

    // Release previous preview URL.
    if (previewObjectURL) {
        URL.revokeObjectURL(previewObjectURL);
    }

    previewObjectURL = URL.createObjectURL(file);

    previewImage.src = previewObjectURL;

    previewContainer.classList.remove("hidden");
    uploadContent.classList.add("hidden");

    fileInfo.classList.remove("hidden");

    fileName.textContent = file.name;
    fileSize.textContent = formatFileSize(file.size);

    analyzeButton.disabled = false;

    resetPreviousResults();

    showToast("PCB image uploaded successfully.");
}


// ======================================================
// REMOVE IMAGE
// ======================================================

removeImageButton.addEventListener("click", (event) => {
    event.stopPropagation();

    if (isAnalyzing) {
        return;
    }

    clearSelectedImage();
});


function clearSelectedImage() {
    selectedFile = null;

    imageInput.value = "";

    previewImage.removeAttribute("src");

    if (previewObjectURL) {
        URL.revokeObjectURL(previewObjectURL);
        previewObjectURL = null;
    }

    previewContainer.classList.add("hidden");
    uploadContent.classList.remove("hidden");

    fileInfo.classList.add("hidden");

    analyzeButton.disabled = true;

    resetPreviousResults();
}


// ======================================================
// RESET RESULTS
// ======================================================

function resetPreviousResults() {
    resultImage.classList.add("hidden");
    resultImage.removeAttribute("src");

    emptyResult.classList.remove("hidden");
    resultFooter.classList.add("hidden");

    metricsSection.classList.add("hidden");
    comparisonSection.classList.add("hidden");

    resultIndicator.textContent = "WAITING";
    resultIndicator.style.color = "";

    getElement("bestConfidence").textContent = "0.00";
    getElement("totalDefects").textContent = "0";
    getElement("inferenceTime").textContent = "0";
    getElement("modelsCompleted").textContent = "0";

    if (confidenceProgress) {
        confidenceProgress.style.width = "0%";
    }

    if (confidenceGauge) {
        confidenceGauge.style.setProperty("--confidence", "0%");
    }

    getElement("modelList").innerHTML = "";

    if (zoomImageButton) {
        zoomImageButton.disabled = true;
    }

    if (downloadImageButton) {
        downloadImageButton.disabled = true;
    }

    closeImageViewer();
}


// ======================================================
// DRAG AND DROP
// ======================================================

uploadZone.addEventListener("dragover", (event) => {
    event.preventDefault();

    if (!isAnalyzing) {
        uploadZone.classList.add("dragging");
    }
});


uploadZone.addEventListener("dragleave", (event) => {
    if (!uploadZone.contains(event.relatedTarget)) {
        uploadZone.classList.remove("dragging");
    }
});


uploadZone.addEventListener("drop", (event) => {
    event.preventDefault();

    uploadZone.classList.remove("dragging");

    if (isAnalyzing) {
        return;
    }

    const file = event.dataTransfer.files[0];

    if (file) {
        handleImage(file);
    }
});


// ======================================================
// LOADING STATE
// ======================================================

function setLoading(isLoading) {
    isAnalyzing = isLoading;

    analyzeButton.disabled = isLoading || !selectedFile;

    const buttonText = analyzeButton.querySelector(
        ".button-text"
    );

    const buttonArrow = analyzeButton.querySelector(
        ".button-arrow"
    );

    if (isLoading) {
        if (buttonText) {
            buttonText.textContent = "Analyzing PCB...";
        }

        if (buttonArrow) {
            buttonArrow.textContent = "◌";
        }

        resultIndicator.textContent = "PROCESSING";
        resultIndicator.style.color = "#a78bfa";

        emptyResult.querySelector("h4").textContent =
            "AI inspection in progress";

        emptyResult.querySelector("p").textContent =
            "Four models are analyzing your PCB image.";

        emptyResult.classList.remove("hidden");

        resultImage.classList.add("hidden");
        resultFooter.classList.add("hidden");

    } else {
        if (buttonText) {
            buttonText.textContent = "Analyze PCB";
        }

        if (buttonArrow) {
            buttonArrow.textContent = "→";
        }

        if (resultIndicator.textContent === "PROCESSING") {
            resultIndicator.textContent = "WAITING";
            resultIndicator.style.color = "";
        }

        emptyResult.querySelector("h4").textContent =
            "Ready for inspection";

        emptyResult.querySelector("p").innerHTML =
            "Your annotated image will<br>appear here after analysis.";
    }
}


// ======================================================
// ANALYZE PCB
// ======================================================

analyzeButton.addEventListener("click", async () => {
    if (!selectedFile) {
        showToast("Please upload a PCB image first.");
        return;
    }

    if (isAnalyzing) {
        return;
    }

    setLoading(true);

    const formData = new FormData();

    formData.append("image", selectedFile);

    try {
        const response = await fetch("/api/predict", {
            method: "POST",
            body: formData
        });

        let data;

        try {
            data = await response.json();
        } catch {
            throw new Error(
                "The server returned an invalid response."
            );
        }

        if (!response.ok || !data.success) {
            throw new Error(
                data.error || "PCB prediction failed."
            );
        }

        if (!data.annotated_image) {
            throw new Error(
                "The server did not return an annotated image."
            );
        }

        displayResults(data);

        showToast("PCB inspection completed successfully.");

    } catch (error) {
        console.error("PCB inspection error:", error);

        showToast(
            error.message ||
            "Unable to connect to the AI inference service."
        );

        resultIndicator.textContent = "FAILED";
        resultIndicator.style.color = "#fb7185";

    } finally {
        setLoading(false);
    }
});


// ======================================================
// DISPLAY RESULTS
// ======================================================

function displayResults(data) {
    const confidence = normalizeConfidence(
        data.best_confidence
    );

    // Annotated image.
    resultImage.src = data.annotated_image;

    resultImage.classList.remove("hidden");
    emptyResult.classList.add("hidden");

    resultFooter.classList.remove("hidden");

    bestModelName.textContent =
        data.best_model || "Unknown Model";

    resultIndicator.textContent = "COMPLETED";
    resultIndicator.style.color = "#34d399";


    // Confidence.
    getElement("bestConfidence").textContent =
        confidence.toFixed(2);

    if (confidenceProgress) {
        confidenceProgress.style.width =
            `${confidence}%`;
    }

    if (confidenceGauge) {
        confidenceGauge.style.setProperty(
            "--confidence",
            `${confidence}%`
        );
    }


    // Defects.
    getElement("totalDefects").textContent =
        safeNumber(data.total_defects);


    // Inference time.
    getElement("inferenceTime").textContent =
        safeNumber(data.inference_time_ms).toFixed(0);


    // Model information.
    const models = data.models || {};

    const successfulModels = Object.values(models).filter(
        model => model && model.status === "success"
    ).length;

    getElement("modelsCompleted").textContent =
        successfulModels;


    // Show analytics.
    metricsSection.classList.remove("hidden");
    comparisonSection.classList.remove("hidden");


    // Enable result actions.
    if (zoomImageButton) {
        zoomImageButton.disabled = false;
    }

    if (downloadImageButton) {
        downloadImageButton.disabled = false;
    }


    // Render model comparison.
    renderModelComparison(
        models,
        data.best_model
    );
}


// ======================================================
// MODEL COMPARISON
// ======================================================

function renderModelComparison(models, bestModel) {
    const modelList = getElement("modelList");

    modelList.innerHTML = "";

    const entries = Object.entries(models || {});

    entries.sort((a, b) => {
        const confidenceA = normalizeConfidence(
            a[1]?.confidence
        );

        const confidenceB = normalizeConfidence(
            b[1]?.confidence
        );

        return confidenceB - confidenceA;
    });


    entries.forEach(([modelName, model]) => {
        model = model || {};

        const confidence = normalizeConfidence(
            model.confidence
        );

        const detections = safeNumber(
            model.detections
        );

        const isBest = modelName === bestModel;

        const isSuccessful =
            model.status === "success";


        // Model card.
        const card = document.createElement("div");

        card.className = "model-card";

        if (isBest) {
            card.classList.add("best");
        }


        // Model details.
        const modelDetails = document.createElement("div");

        const modelTitle = document.createElement("div");

        modelTitle.className = "model-name";
        modelTitle.textContent = modelName;


        // Best model badge.
        if (isBest) {
            const bestTag = document.createElement("span");

            bestTag.className = "best-tag";
            bestTag.textContent = "BEST";

            modelTitle.appendChild(bestTag);
        }


        // Status.
        const status = document.createElement("div");

        status.className = "model-status";

        status.textContent = isSuccessful
            ? "Prediction completed"
            : "Model unavailable";


        // Confidence bar.
        const bar = document.createElement("div");

        bar.className = "model-bar";

        const barFill = document.createElement("div");

        barFill.className = "model-bar-fill";

        barFill.style.width =
            `${confidence}%`;

        bar.appendChild(barFill);


        modelDetails.appendChild(modelTitle);
        modelDetails.appendChild(status);
        modelDetails.appendChild(bar);


        // Confidence value.
        const confidenceElement =
            document.createElement("div");

        confidenceElement.className =
            "model-confidence";

        confidenceElement.textContent =
            isSuccessful
                ? `${confidence.toFixed(2)}%`
                : "—";


        // Defect count.
        const detectionElement =
            document.createElement("div");

        detectionElement.className =
            "model-detections";

        detectionElement.textContent =
            isSuccessful
                ? `${detections} defects`
                : "Failed";


        card.appendChild(modelDetails);
        card.appendChild(confidenceElement);
        card.appendChild(detectionElement);

        modelList.appendChild(card);
    });
}


// ======================================================
// DOWNLOAD ANNOTATED IMAGE
// ======================================================

function downloadResultImage() {
    const imageSource = resultImage.src;

    if (!imageSource) {
        showToast("No inspection result available.");
        return;
    }

    const link = document.createElement("a");

    link.href = imageSource;
    link.download = "pcbvision-inspection-result.png";

    document.body.appendChild(link);

    link.click();

    link.remove();

    showToast("Download started.");
}


if (downloadImageButton) {
    downloadImageButton.addEventListener(
        "click",
        downloadResultImage
    );
}


if (viewerDownloadButton) {
    viewerDownloadButton.addEventListener(
        "click",
        downloadResultImage
    );
}


// ======================================================
// IMAGE VIEWER
// ======================================================

function openImageViewer() {
    if (!resultImage.src) {
        showToast("No result image available.");
        return;
    }

    zoomedImage.src = resultImage.src;

    imageViewer.classList.remove("hidden");

    document.body.style.overflow = "hidden";

    resetZoom();

    fitImageToStage();
}


function closeImageViewer() {
    if (!imageViewer) {
        return;
    }

    imageViewer.classList.add("hidden");

    document.body.style.overflow = "";

    isDragging = false;
}


if (zoomImageButton) {
    zoomImageButton.addEventListener(
        "click",
        openImageViewer
    );
}


if (closeViewerButton) {
    closeViewerButton.addEventListener(
        "click",
        closeImageViewer
    );
}


// Close viewer by clicking outside image.
imageViewer.addEventListener("click", (event) => {
    if (event.target === imageViewer) {
        closeImageViewer();
    }
});


// ======================================================
// ZOOM CONTROLS
// ======================================================

function resetZoom() {
    currentZoom = 1;

    translateX = 0;
    translateY = 0;

    updateZoom();
}


function updateZoom() {
    zoomedImage.style.transform =
        `translate(${translateX}px, ${translateY}px) scale(${currentZoom})`;

    zoomLevel.textContent =
        `${Math.round(currentZoom * 100)}%`;
}


function zoomBy(amount) {
    currentZoom = clamp(
        currentZoom + amount,
        minZoom,
        maxZoom
    );

    updateZoom();
}


if (zoomInButton) {
    zoomInButton.addEventListener("click", () => {
        zoomBy(0.2);
    });
}


if (zoomOutButton) {
    zoomOutButton.addEventListener("click", () => {
        zoomBy(-0.2);
    });
}


if (fitImageButton) {
    fitImageButton.addEventListener("click", () => {
        fitImageToStage();
    });
}


// ======================================================
// FIT IMAGE TO VIEWER
// ======================================================

function fitImageToStage() {
    if (!zoomedImage.naturalWidth) {
        return;
    }

    const stageWidth = viewerStage.clientWidth;
    const stageHeight = viewerStage.clientHeight;

    const imageWidth = zoomedImage.naturalWidth;
    const imageHeight = zoomedImage.naturalHeight;

    const scaleX = stageWidth / imageWidth;
    const scaleY = stageHeight / imageHeight;

    currentZoom = Math.min(scaleX, scaleY, 1);

    translateX = 0;
    translateY = 0;

    updateZoom();
}


zoomedImage.addEventListener("load", () => {
    fitImageToStage();
});


// ======================================================
// MOUSE WHEEL ZOOM
// ======================================================

viewerStage.addEventListener(
    "wheel",
    (event) => {
        if (imageViewer.classList.contains("hidden")) {
            return;
        }

        event.preventDefault();

        const direction =
            event.deltaY < 0
                ? 0.15
                : -0.15;

        zoomBy(direction);
    },
    { passive: false }
);


// ======================================================
// IMAGE DRAG / PAN
// ======================================================

viewerStage.addEventListener("pointerdown", (event) => {
    if (event.target !== zoomedImage) {
        return;
    }

    isDragging = true;

    dragStartX = event.clientX - translateX;
    dragStartY = event.clientY - translateY;

    lastPointerX = event.clientX;
    lastPointerY = event.clientY;

    viewerStage.classList.add("dragging");

    viewerStage.setPointerCapture(event.pointerId);
});


viewerStage.addEventListener("pointermove", (event) => {
    if (!isDragging) {
        return;
    }

    translateX = event.clientX - dragStartX;
    translateY = event.clientY - dragStartY;

    lastPointerX = event.clientX;
    lastPointerY = event.clientY;

    updateZoom();
});


function stopDragging() {
    isDragging = false;

    viewerStage.classList.remove("dragging");
}


viewerStage.addEventListener(
    "pointerup",
    stopDragging
);

viewerStage.addEventListener(
    "pointercancel",
    stopDragging
);

viewerStage.addEventListener(
    "lostpointercapture",
    stopDragging
);


// ======================================================
// KEYBOARD SHORTCUTS
// ======================================================

document.addEventListener("keydown", (event) => {
    if (imageViewer.classList.contains("hidden")) {
        return;
    }

    if (event.key === "Escape") {
        closeImageViewer();
    }

    if (event.key === "+" || event.key === "=") {
        zoomBy(0.2);
    }

    if (event.key === "-") {
        zoomBy(-0.2);
    }

    if (event.key === "0") {
        fitImageToStage();
    }
});


// ======================================================
// API HEALTH STATUS
// ======================================================

async function checkSystemStatus() {
    const statusElement = getElement("systemStatus");

    try {
        const response = await fetch("/api/health");

        if (response.ok) {
            statusElement.textContent = "AI SYSTEM";

            const dot = document.querySelector(
                ".status-dot"
            );

            if (dot) {
                dot.style.background = "#34d399";
            }

        } else {
            statusElement.textContent = "OFFLINE";
        }

    } catch (error) {
        console.error("Health check failed:", error);

        statusElement.textContent = "OFFLINE";
    }
}


// ======================================================
// INITIALIZATION
// ======================================================

checkSystemStatus();

console.log("PCBVision AI frontend initialized.");