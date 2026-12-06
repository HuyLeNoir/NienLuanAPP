export interface VideoMetadataDto {
    id: string;
    original_name: string;
    filename: string;
    file_size_bytes: number;
    file_size_human: string;
    duration_seconds: number;
    width: number;
    height: number;
    fps: number;
    total_frames: number;
    created_at: string;
    stream_url: string;
}

export type VideoMetadata = VideoMetadataDto;

export interface VideoAnalysisOptionsDto {
    threshold: number;
    frame_count: number;
}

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
    result?: AudioScoreItem[];
}

export interface VisualClassifierResult {
    pred_idx?: number;
    pred_label?: string;
    confidence?: number;
    mean_preds?: AudioScoreItem[] | number[];
}

export interface VideoAnalysisResultsDto {
    video_id?: string;
    audio?: AudioResult;
    visual_classifier?: VisualClassifierResult;
    objects?: ObjectsResult;
    object?: ObjectsResult;
    concepts?: ConceptsResult;
}

export interface VideoAnalysisResultDto {
    video_id: string;
    results: VideoAnalysisResultsDto;
}

export type VideoAnalysisResult = VideoAnalysisResultDto;

export interface RagCitation {
    chunk_id: string;
    art_type: string;
    source_title: string;
    section: string;
    score: number;
    excerpt: string;
}

export interface CulturalInsightSignalsSummary {
    audio_label?: string | null;
    audio_display?: string;
    audio_confidence?: number;
    visual_label?: string | null;
    visual_display?: string;
    visual_confidence?: number;
    positive_concepts?: string[];
    object_labels?: string[];
}

export interface CulturalInsight {
    video_id: string;
    summary: string;
    citations: RagCitation[];
    signals_summary?: CulturalInsightSignalsSummary;
    model?: string;
    used_fallback?: boolean;
    generated_at?: string;
}

export interface ProcessedVideoMetadataDto {
    video_id?: string;
    audio?: AudioResult;
    visual_classifier?: VisualClassifierResult;
    object?: ObjectsResult;
    objects?: ObjectsResult;
    concepts?: ConceptsResult;
    cultural_insight?: CulturalInsight;
}

export interface ChatTurn {
    role: "user" | "model";
    content: string;
}

export interface VideoAttachmentDto {
    name: string;
    sizeBytes: number;
}

export interface VideoChatRequestDto {
    message: string;
    history: ChatTurn[];
}

export interface ChatHistoryMessageDto {
    id: string;
    role: "user" | "assistant";
    type: "text";
    text: string;
    videoId: string;
    attachment?: VideoAttachmentDto;
    citations?: RagCitation[];
}

export type ChatHistoryStorageDto = Record<string, ChatHistoryMessageDto[]>;

interface ConversationMessageBaseDto {
    id: string;
    videoId?: string;
}

export type ConversationMessageDto =
    | (ConversationMessageBaseDto & {
          role: "user" | "assistant";
          type: "text";
          text: string;
          attachment?: VideoAttachmentDto;
          citations?: RagCitation[];
      })
    | (ConversationMessageBaseDto & {
          role: "user";
          type: "video";
          video: VideoMetadataDto;
      })
    | (ConversationMessageBaseDto & {
          role: "assistant";
          type: "processing";
          text: string;
      })
    | (ConversationMessageBaseDto & {
          role: "assistant";
          type: "result";
          analysis: VideoAnalysisResultDto;
          text?: never;
      })
    | (ConversationMessageBaseDto & {
          role: "assistant";
          type: "result";
          text: string;
          analysis?: never;
      })
    | (ConversationMessageBaseDto & {
          role: "assistant";
          type: "upload-zone";
          text?: string;
      });

type WithoutMessageId<T> = T extends { id: string } ? Omit<T, "id"> : never;
export type NewConversationMessageDto = WithoutMessageId<ConversationMessageDto>;

export interface ChatResponse {
    video_id: string;
    answer: string;
    citations: RagCitation[];
    model?: string;
    used_fallback?: boolean;
}
