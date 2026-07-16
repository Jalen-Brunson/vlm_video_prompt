import { app } from "../../scripts/app.js";

// Show only `output_count` chunk_N sockets on LoadPromptChunksMulti.
// Layout contract with nodes.py: outputs[0] = chunk_count, outputs[1..] = chunk_N,
// so we only ever add/remove tail sockets and slot indices stay aligned with
// the backend's RETURN_TYPES.
const NODE_NAME = "LoadPromptChunksMulti";
const MAX_OUTPUTS = 32;

app.registerExtension({
    name: "vlm_video_prompt.dynamicOutputs",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_NAME) return;

        nodeType.prototype.syncChunkOutputs = function () {
            const w = (this.widgets || []).find((x) => x.name === "output_count");
            if (!w || !this.outputs) return;
            const want = Math.max(1, Math.min(MAX_OUTPUTS, Math.round(w.value || 1)));
            while (this.outputs.length - 1 > want) {
                this.removeOutput(this.outputs.length - 1);
            }
            while (this.outputs.length - 1 < want) {
                this.addOutput(`chunk_${this.outputs.length}`, "STRING");
            }
            this.setDirtyCanvas(true, true);
        };

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            onNodeCreated?.apply(this, arguments);
            const w = (this.widgets || []).find((x) => x.name === "output_count");
            if (w) {
                const orig = w.callback;
                w.callback = (...args) => {
                    const r = orig?.apply(this, args);
                    this.syncChunkOutputs();
                    return r;
                };
            }
            this.syncChunkOutputs();
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = onConfigure?.apply(this, arguments);
            this.syncChunkOutputs();
            return r;
        };
    },
});
