export interface DetectionItem {
    class: string;
    confidence: number;
    bbox?: [number, number, number, number];
    has_mask?: boolean;
    detection_id?: string;
    mask_error?: string;
}

export interface FrameDetections {
    clothing?: DetectionItem[];
    objects?: DetectionItem[];
}

export interface FrameItem {
    frame_index: number;
    image: string;
    detections?: FrameDetections;
}

export interface ObjectsResult {
    video_id?: string;
    frames_analyzed?: number;
    counts?: Record<string, number>;
    frames?: FrameItem[];
    metadata_path?: string;
    output_dir?: string;
}

export interface ConceptPrediction {
    concept: string;
    confidence: number;
}

export interface ConceptScoreItem {
    concept_id: string;
    prob: number;
}

export interface ConceptsResult {
    positive_prediction?: string[];
    mean_score?: ConceptScoreItem[];
    topk_mean_score?: ConceptScoreItem[];
    predictions?: ConceptPrediction[];
    threshold?: number;
}

export interface AudioScoreItem {
    label: string;
    confidence: number;
}

export interface AudioResult {
    predicted_class_index?: number;
    predicted_class_name?: string;
    confidence?: number;
    result?: AudioScoreItem[] | Record<string, number> | Record<string, unknown>;
}

export interface VisualClassifierResult {
    pred_idx?: number;
    pred_label?: string;
    confidence?: number;
    mean_preds?: number[];
}

export interface VideoAnalysisResult {
    video_id: string;
    results: {
        audio?: AudioResult | Record<string, unknown>;
        visual_classifier?: VisualClassifierResult | Record<string, unknown>;
        objects?: ObjectsResult | Record<string, unknown>;
        object?: ObjectsResult | Record<string, unknown>;
        concepts?: ConceptsResult | Record<string, unknown>;
        [key: string]: unknown;
    };
}
