const API_BASE_URL = "https://truthlens-ai-public-ml7myivt2-deepa-e53d.vercel.app";

const imageInput = document.getElementById("imageInput");
const preview = document.getElementById("preview");
const result = document.getElementById("result");
const analyzeBtn = document.getElementById("analyzeBtn");
const uploadArea = document.getElementById("uploadArea");

const menuToggle = document.getElementById("menuToggle");
const navMenu = document.getElementById("navMenu");

let selectedFile = null;
let previewURL = null;

// MOBILE NAVIGATION

menuToggle.addEventListener("click", () => {
    const isOpen = navMenu.classList.toggle("open");

    menuToggle.setAttribute("aria-expanded", isOpen);
});

document.querySelectorAll(".nav-link").forEach(link => {

    link.addEventListener("click", () => {

        navMenu.classList.remove("open");

        menuToggle.setAttribute("aria-expanded", "false");

        document.querySelectorAll(".nav-link").forEach(item => {
            item.classList.remove("active");
        });

        link.classList.add("active");

    });

});


// IMAGE SELECTION

imageInput.addEventListener("change", function () {
    handleFile(this.files[0]);
});


function handleFile(file) {

    if (!file) return;

    result.replaceChildren();

    const allowedTypes = [
        "image/jpeg",
        "image/png",
        "image/webp"
    ];

    if (!allowedTypes.includes(file.type)) {

        selectedFile = null;
        imageInput.value = "";

        showMessage("Please upload a JPG, PNG or WEBP image.");

        return;
    }

    if (file.size > 10 * 1024 * 1024) {

        selectedFile = null;
        imageInput.value = "";

        showMessage("Image size must be less than 10 MB.");

        return;
    }

    selectedFile = file;

    if (previewURL) {
        URL.revokeObjectURL(previewURL);
    }

    previewURL = URL.createObjectURL(file);

    preview.replaceChildren();

    const image = document.createElement("img");

    image.src = previewURL;
    image.alt = "Selected image preview";

    preview.appendChild(image);

    showMessage("Image uploaded successfully. Ready for analysis!");

}


function showMessage(message) {

    result.replaceChildren();

    const text = document.createElement("p");

    text.className = "result-detail";
    text.textContent = message;

    result.appendChild(text);

}


// DRAG AND DROP

["dragenter", "dragover"].forEach(eventName => {

    uploadArea.addEventListener(eventName, event => {

        event.preventDefault();

        uploadArea.classList.add("drag-over");

    });

});


["dragleave", "drop"].forEach(eventName => {

    uploadArea.addEventListener(eventName, event => {

        event.preventDefault();

        uploadArea.classList.remove("drag-over");

    });

});


uploadArea.addEventListener("drop", event => {

    const file = event.dataTransfer.files[0];

    if (file) {
        handleFile(file);
    }

});


// RESULT DISPLAY

function displayResult(data) {

    result.replaceChildren();

    const heading = document.createElement("h3");

    heading.className = "result-title";
    heading.textContent = "Detection Result";

    const prediction = document.createElement("h2");

    prediction.className = "result-value";
    prediction.textContent = data.result;

    const label = document.createElement("p");

    label.className = "result-detail";
    label.textContent = "Model Label: " + data.model_label;

    const confidence = document.createElement("p");

    confidence.className = "result-detail";
    confidence.textContent = "Model Confidence: " + data.confidence + "%";

    const message = document.createElement("p");

    message.className = "result-detail";
    message.textContent = data.message;

    result.append(
        heading,
        prediction,
        label,
        confidence,
        message
    );

}


async function prepareImageForUpload(file) {

    const bitmap = await createImageBitmap(file);

    try {

        const canvas = document.createElement("canvas");

        const context = canvas.getContext("2d");

        let scale = Math.min(
            1,
            1600 / bitmap.width,
            1600 / bitmap.height
        );

        let quality = 0.85;

        for (let attempt = 0; attempt < 8; attempt++) {

            canvas.width = Math.max(
                1,
                Math.round(bitmap.width * scale)
            );

            canvas.height = Math.max(
                1,
                Math.round(bitmap.height * scale)
            );

            context.fillStyle = "#ffffff";

            context.fillRect(
                0,
                0,
                canvas.width,
                canvas.height
            );

            context.drawImage(
                bitmap,
                0,
                0,
                canvas.width,
                canvas.height
            );

            const blob = await new Promise((resolve, reject) => {

                canvas.toBlob(
                    result => {
                        if (result) resolve(result);
                        else reject(new Error("Compression failed."));
                    },
                    "image/jpeg",
                    quality
                );

            });

            if (blob.size <= 3.5 * 1024 * 1024) {

                return new File(
                    [blob],
                    "truthlens-image.jpg",
                    { type: "image/jpeg" }
                );

            }

            if (quality > 0.55) {
                quality -= 0.08;
            } else {
                scale *= 0.8;
                quality = 0.75;
            }
        }

        throw new Error("Image exceeds the upload limit.");

    } finally {

        bitmap.close();

    }
}


// AI IMAGE ANALYSIS


async function analyzeImage() {

    if (!selectedFile) {
        showMessage("Please upload an image first!");
        return;
    }

    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Analyzing Image...";

    result.replaceChildren();

    showMessage("Preparing your image...");

    try {

        const compressedImage = await prepareImageForUpload(
            selectedFile
        );

        const formData = new FormData();

        formData.append(
            "image",
            compressedImage,
            compressedImage.name
        );

        showMessage("AI is analyzing your image. Please wait...");

        const response = await fetch(
            `${API_BASE_URL}/analyze`,
            {
                method: "POST",
                body: formData
            }
        );

        const contentType =
            response.headers.get("content-type") || "";

        let data;

        if (contentType.includes("application/json")) {
            data = await response.json();
        } else {
            const text = await response.text();

            throw new Error(
                `Server returned HTTP ${response.status}: ` +
                text.slice(0, 200)
            );
        }

        if (!response.ok) {
            throw new Error(
                data.error || `HTTP Error ${response.status}`
            );
        }

        displayResult(data);

    } catch (error) {

        console.error("TruthLens image analysis error:", error);

        showMessage(
            "Error: " + error.message
        );

    } finally {

        analyzeBtn.disabled = false;

        analyzeBtn.innerHTML =
            "✦ Analyze Image <span>→</span>";

    }
}


// =====================================
// VIDEO AI DETECTION
// =====================================

const videoInput = document.getElementById("videoInput");

const videoPreview = document.getElementById("videoPreview");

const videoResult = document.getElementById("videoResult");

const analyzeVideoBtn = document.getElementById("analyzeVideoBtn");

let selectedVideo = null;

let videoPreviewURL = null;


// VIDEO SELECTION

videoInput.addEventListener("change", function () {

    const file = this.files[0];

    if (!file) return;

    videoResult.replaceChildren();

    selectedVideo = null;

    const allowedTypes = [
        "video/mp4",
        "video/webm",
        "video/quicktime"
    ];

    if (!allowedTypes.includes(file.type)) {

        videoInput.value = "";

        showVideoMessage("Please upload MP4, WEBM or MOV video.");

        return;
    }

    if (file.size > 100 * 1024 * 1024) {

        videoInput.value = "";

        showVideoMessage("Video size must be less than 100 MB.");

        return;
    }

    selectedVideo = file;

    if (videoPreviewURL) {
        URL.revokeObjectURL(videoPreviewURL);
    }

    videoPreviewURL = URL.createObjectURL(file);

    videoPreview.replaceChildren();

    const video = document.createElement("video");

    video.src = videoPreviewURL;

    video.controls = true;

    video.preload = "metadata";

    video.className = "video-preview";

    videoPreview.appendChild(video);

    showVideoMessage("Video uploaded successfully. Ready for analysis!");

});


// VIDEO RESULT MESSAGE

function showVideoMessage(message) {

    videoResult.replaceChildren();

    const text = document.createElement("p");

    text.className = "result-detail";

    text.textContent = message;

    videoResult.appendChild(text);

}


// EXTRACT VIDEO FRAMES

async function extractVideoFrames(file) {

    return new Promise((resolve, reject) => {

        const video = document.createElement("video");

        const url = URL.createObjectURL(file);

        const canvas = document.createElement("canvas");

        const context = canvas.getContext("2d");

        video.preload = "metadata";

        video.muted = true;

        video.onloadedmetadata = async () => {

            try {

                const duration = video.duration;

                if (!Number.isFinite(duration) || duration <= 0) {
                    throw new Error("Invalid video duration.");
                }

                if (!video.videoWidth || !video.videoHeight) {
                    throw new Error("Invalid video dimensions.");
                }

                const totalFrames = Math.min(
                    8,
                    Math.max(1, Math.ceil(duration / 2))
                );

                const scale = Math.min(
                    1,
                    640 / video.videoWidth,
                    640 / video.videoHeight
                );

                canvas.width = Math.max(
                    1,
                    Math.round(video.videoWidth * scale)
                );

                canvas.height = Math.max(
                    1,
                    Math.round(video.videoHeight * scale)
                );

                const frames = [];

                for (let i = 0; i < totalFrames; i++) {

                    const time = (
                        (i + 1) / (totalFrames + 1)
                    ) * duration;

                    await new Promise((res, rej) => {

                        const onSeeked = () => {
                            cleanup();
                            res();
                        };

                        const onError = () => {
                            cleanup();
                            rej(
                                new Error("Could not read video frame.")
                            );
                        };

                        const cleanup = () => {

                            video.removeEventListener(
                                "seeked",
                                onSeeked
                            );

                            video.removeEventListener(
                                "error",
                                onError
                            );

                        };

                        video.addEventListener("seeked", onSeeked);

                        video.addEventListener("error", onError);

                        video.currentTime = time;

                    });

                    context.drawImage(
                        video,
                        0,
                        0,
                        canvas.width,
                        canvas.height
                    );

                    const blob = await new Promise((res, rej) => {

                        canvas.toBlob(
                            result => {

                                if (result) {
                                    res(result);
                                } else {
                                    rej(
                                        new Error("Frame conversion failed.")
                                    );
                                }

                            },
                            "image/jpeg",
                            0.85
                        );

                    });

                    frames.push(blob);

                }

                URL.revokeObjectURL(url);

                resolve(frames);

            } catch (error) {

                URL.revokeObjectURL(url);

                reject(error);

            }

        };

        video.onerror = () => {

            URL.revokeObjectURL(url);

            reject(new Error("Unable to load video."));

        };

        video.src = url;

    });

}


// VIDEO RESULT DISPLAY

function displayVideoResult(data) {

    videoResult.replaceChildren();

    const heading = document.createElement("h3");

    heading.className = "result-title";

    heading.textContent = "Video Detection Result";

    const prediction = document.createElement("h2");

    prediction.className = "result-value";

    prediction.textContent = data.result;

    const label = document.createElement("p");

    label.className = "result-detail";

    label.textContent = "Model Label: " + data.model_label;

    const confidence = document.createElement("p");

    confidence.className = "result-detail";

    confidence.textContent =
        "Model Confidence: " + data.confidence + "%";

    const frames = document.createElement("p");

    frames.className = "result-detail";

    frames.textContent =
        "Frames Analyzed: " + data.frames_analyzed;

    const message = document.createElement("p");

    message.className = "result-detail";

    message.textContent = data.message;

    videoResult.append(
        heading,
        prediction,
        label,
        confidence,
        frames,
        message
    );

}


// MAIN VIDEO ANALYSIS

async function analyzeVideo() {

    if (!selectedVideo) {

        showVideoMessage("Please upload a video first!");

        return;
    }

    analyzeVideoBtn.disabled = true;

    analyzeVideoBtn.textContent = "Analyzing Video...";

    videoResult.replaceChildren();

    showVideoMessage("Extracting video frames. Please wait...");

    try {

        const frames = await extractVideoFrames(selectedVideo);

        const formData = new FormData();

        frames.forEach((frame, index) => {

            formData.append(
                "frames",
                frame,
                `frame-${index}.jpg`
            );

        });

        showVideoMessage(
            "AI is analyzing " + frames.length + " video frames..."
        );

        const response = await fetch(
            `${API_BASE_URL}/analyze-video`,
            {
                method: "POST",
                body: formData
            }
        );

        const data = await response.json();

        if (!response.ok) {

            throw new Error(
                data.error || "Video detection failed."
            );

        }

        displayVideoResult(data);

    } catch (error) {

        showVideoMessage("Error: " + error.message);

    } finally {

        analyzeVideoBtn.disabled = false;

        analyzeVideoBtn.innerHTML =
            "✦ Analyze Video <span>→</span>";

    }

}