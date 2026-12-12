(() => {
    const form = document.getElementById("upload-form");
    const fileInput = document.getElementById("image-file");
    const status = document.getElementById("status");
    const summary = document.getElementById("summary");
    const image = document.getElementById("source-image");
    const canvasWrap = document.getElementById("canvas-wrap");
    const overlay = document.getElementById("overlay");
    const drawToggle = document.getElementById("draw-toggle");
    const finishDrawing = document.getElementById("finish-drawing");
    const deleteSelected = document.getElementById("delete-selected");
    const exportButton = document.getElementById("export");
    const clearButton = document.getElementById("clear");

    let active = null;
    let drawing = false;
    let draft = [];
    let selectedId = null;

    function setStatus(message, isError = false) {
        status.textContent = message;
        status.classList.toggle("error", isError);
    }

    function updateButtons() {
        const hasAnalysis = Boolean(active);
        drawToggle.disabled = !hasAnalysis;
        finishDrawing.disabled = !hasAnalysis || !drawing || draft.length < 3;
        deleteSelected.disabled = !hasAnalysis || !selectedId;
        exportButton.disabled = !hasAnalysis;
        clearButton.disabled = !hasAnalysis;
        drawToggle.textContent = drawing ? "Cancel drawing" : "Draw instance";
    }

    function render() {
        if (!active) return;
        overlay.setAttribute("viewBox", `0 0 ${active.width} ${active.height}`);
        overlay.replaceChildren();

        active.polygons.forEach((polygon, index) => {
            const shape = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
            shape.setAttribute("points", polygon.points.map(point => point.join(",")).join(" "));
            shape.setAttribute("class", `polygon${polygon.id === selectedId ? " selected" : ""}`);
            shape.addEventListener("click", event => {
                event.stopPropagation();
                if (!drawing) {
                    selectedId = polygon.id;
                    render();
                }
            });
            overlay.appendChild(shape);

            const center = polygon.points.reduce(
                (sum, point) => [sum[0] + point[0] / polygon.points.length, sum[1] + point[1] / polygon.points.length],
                [0, 0]
            );
            const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
            label.setAttribute("x", center[0]);
            label.setAttribute("y", center[1]);
            label.setAttribute("class", "label");
            label.textContent = Number.isFinite(polygon.confidence)
                ? `instance ${index + 1} · ${(polygon.confidence * 100).toFixed(0)}%`
                : `instance ${index + 1}`;
            overlay.appendChild(label);
        });

        if (draft.length) {
            const draftShape = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
            draftShape.setAttribute("points", draft.map(point => point.join(",")).join(" "));
            draftShape.setAttribute("class", "polygon draft");
            overlay.appendChild(draftShape);
        }
        summary.textContent = `${active.polygons.length} instance${active.polygons.length === 1 ? "" : "s"} · ${active.filename}`;
        updateButtons();
    }

    async function savePolygons() {
        const response = await fetch("/api/polygons", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ analysis_id: active.id, polygons: active.polygons })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Could not save polygon edits.");
        active = data;
        render();
    }

    async function analyze(formData) {
        setStatus("Running instance segmentation…");
        const response = await fetch("/api/analyze", { method: "POST", body: formData });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Analysis failed.");
        active = data;
        selectedId = null;
        draft = [];
        drawing = false;
        image.src = data.image_url;
        image.alt = `Image with ${data.instance_count} detected instances`;
        canvasWrap.hidden = false;
        image.onload = render;
        if (image.complete) render();
        setStatus("Instance segmentation complete.");
    }

    form.addEventListener("submit", async event => {
        event.preventDefault();
        const file = fileInput.files[0];
        if (!file) {
            setStatus("Choose an image or select a public sample.", true);
            return;
        }
        const formData = new FormData();
        formData.append("image", file);
        try {
            await analyze(formData);
        } catch (error) {
            setStatus(error.message, true);
        }
    });

    document.querySelectorAll("[data-sample]").forEach(button => {
        button.addEventListener("click", async () => {
            const formData = new FormData();
            formData.append("sample", button.dataset.sample);
            try {
                await analyze(formData);
            } catch (error) {
                setStatus(error.message, true);
            }
        });
    });

    drawToggle.addEventListener("click", () => {
        drawing = !drawing;
        draft = [];
        selectedId = null;
        overlay.style.cursor = drawing ? "crosshair" : "";
        render();
    });

    overlay.addEventListener("click", event => {
        if (!drawing) return;
        const bounds = overlay.getBoundingClientRect();
        const x = (event.clientX - bounds.left) * active.width / bounds.width;
        const y = (event.clientY - bounds.top) * active.height / bounds.height;
        draft.push([x, y]);
        render();
    });

    finishDrawing.addEventListener("click", async () => {
        if (draft.length < 3) return;
        active.polygons.push({ id: crypto.randomUUID(), points: draft, confidence: null });
        draft = [];
        drawing = false;
        overlay.style.cursor = "";
        try {
            await savePolygons();
            setStatus("Polygon saved.");
        } catch (error) {
            setStatus(error.message, true);
        }
    });

    deleteSelected.addEventListener("click", async () => {
        active.polygons = active.polygons.filter(polygon => polygon.id !== selectedId);
        selectedId = null;
        try {
            await savePolygons();
            setStatus("Selected instance deleted.");
        } catch (error) {
            setStatus(error.message, true);
        }
    });

    exportButton.addEventListener("click", async () => {
        const response = await fetch("/export.xlsx", { method: "POST" });
        if (!response.ok) {
            const data = await response.json();
            setStatus(data.error || "Excel export failed.", true);
            return;
        }
        const blob = await response.blob();
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = "instance_results.xlsx";
        link.click();
        URL.revokeObjectURL(url);
        setStatus("Excel file exported.");
    });

    clearButton.addEventListener("click", async () => {
        const response = await fetch("/api/clear", { method: "POST" });
        if (!response.ok) {
            setStatus("Could not clear the current analysis.", true);
            return;
        }
        active = null;
        selectedId = null;
        draft = [];
        drawing = false;
        image.removeAttribute("src");
        canvasWrap.hidden = true;
        summary.textContent = "Choose an image to begin.";
        setStatus("Analysis cleared.");
        updateButtons();
    });

    updateButtons();
})();
