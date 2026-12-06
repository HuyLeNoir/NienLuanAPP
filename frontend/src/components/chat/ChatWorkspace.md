# ChatWorkspace

Tài liệu giải thích `ChatWorkspace.tsx`, thành phần điều phối chính cho luồng tải video, phân tích AI, xem lịch sử và trò chuyện RAG của VisionAI Studio.

## Vị trí và vai trò

- Component: [`ChatWorkspace.tsx`](./ChatWorkspace.tsx)
- Route chat mới: [`page.tsx`](../../app/page.tsx)
- Route chat theo video: [`[video_id]/page.tsx`](../../app/[video_id]/page.tsx)
- Thành phần client, sử dụng `"use client"`

`ChatWorkspace` không xử lý riêng giao diện từng tin nhắn hay từng control. Nó giữ trạng thái trung tâm, gọi API và truyền callback xuống các component con.

## Cấu trúc giao diện

```text
SidebarProvider
├── Header
│   ├── SidebarTrigger
│   ├── Logo / tên ứng dụng
│   └── Trạng thái Online
├── ChatSidebar
│   ├── Tìm kiếm video
│   ├── Cuộc trò chuyện mới
│   └── Danh sách lịch sử
├── Main
│   ├── MessageScroller
│   │   └── MessageBubble[]
│   └── ChatComposer
└── AnalysisOptionsPanel
```

## Props

```ts
interface ChatWorkspaceProps {
    initialVideoId?: string;
}
```

- `initialVideoId`: ID video lấy từ route `/[video_id]`.
- Khi không có prop, component mở trạng thái chat mới.
- Sau khi upload thành công, component chuyển route sang `/[video_id]`.

## Các component con

| Component | Vai trò |
| --- | --- |
| [`ChatSidebar.tsx`](./ChatSidebar.tsx) | Hiển thị lịch sử video, tìm kiếm, tạo chat mới và chuyển route video. |
| [`ChatComposer.tsx`](./ChatComposer.tsx) | Nhập câu hỏi, đính kèm video, hiển thị tiến trình upload và gợi ý câu hỏi. |
| [`MessageBubble.tsx`](./MessageBubble.tsx) | Render từng loại tin nhắn: text, video, processing, kết quả phân tích và upload-zone. |
| [`AnalysisOptionsPanel.tsx`](./AnalysisOptionsPanel.tsx) | Chọn `frame_count`, `threshold` và `raw_json`. |
| `useVideoHistory` | [`useVideoHistory.ts`](../../hooks/useVideoHistory.ts) tải và lọc danh sách video. |
| `chat-storage` | [`chat-storage.ts`](../../lib/chat-storage.ts) lưu tối đa 100 tin nhắn chat RAG của mỗi video trong `localStorage`. |

## Kiểu dữ liệu chính

### Message

```ts
type Message = ConversationMessageDto;
```

`ConversationMessageDto` là union type trong [`interface.ts`](../../lib/interface.ts). Một tin nhắn có thể là:

- `text`: tin nhắn văn bản.
- `video`: video metadata đã tải lên.
- `processing`: trạng thái đang phân tích hoặc đang hỏi RAG.
- `result`: kết quả phân tích hoặc thông báo lỗi dạng text.
- `upload-zone`: gợi ý phân tích lại video chưa được xử lý.

Union này giúp component giao diện kiểm tra rõ theo `type` thay vì sử dụng cấu trúc tùy ý.

### StoredChatMessage

```ts
type StoredChatMessage = ChatHistoryMessageDto;
```

Chỉ lưu các tin nhắn chat dạng `text` vào `localStorage`, không lưu message UI như video card, loading hoặc kết quả phân tích. Tin nhắn lưu cho RAG có `role`, `text`, `videoId`, và tùy chọn `attachment` hoặc `citations`.

## State

| State | Kiểu | Ý nghĩa |
| --- | --- | --- |
| `messages` | `Message[]` | Tin nhắn và thẻ UI của phiên hiện tại. |
| `activeVideoId` | `string \| null` | Video đang được mở. |
| `activeVideoIdRef` | `string \| null` | Ref đồng bộ cho kiểm tra async để tránh xử lý kết quả của video cũ. |
| `selectedVideoFile` | `File \| null` | Video đính kèm chưa được upload. |
| `isUploadingVideo` | `boolean` | Đang upload file. |
| `uploadProgress` | `number` | Tỷ lệ upload từ `XMLHttpRequest`. |
| `attachmentError` | `string \| null` | Lỗi file đính kèm hoặc upload. |
| `options` | `AnalysisOptions` | Tham số phân tích và chế độ hiển thị JSON. |
| `analyzingVideoIds` | `string[]` | Danh sách video đang phân tích. |
| `chatMessagesByVideoId` | `Record<string, StoredChatMessage[]>` | Lịch sử RAG đã load hoặc vừa phát sinh theo từng video. |
| `insightsByVideoId` | `Record<string, CulturalInsight>` | Thông tin thuyết minh văn hóa theo video. |
| `chatInput` | `string` | Nội dung câu hỏi đang nhập. |
| `isSendingChat` | `boolean` | Đang upload, phân tích hoặc truy vấn chat. |

Mặc định `messages` bắt đầu với `WELCOME_MESSAGE`.

## State từ custom hook

`useVideoHistory()` cung cấp:

- `videoHistory`: danh sách đầy đủ video.
- `filteredHistory`: danh sách sau khi tìm kiếm theo `original_name`.
- `isLoadingHistory`: trạng thái tải danh sách.
- `hasLoadedVideoHistory`: xác nhận đã thực hiện lần tải đầu tiên.
- `loadVideoHistory`: tải lại danh sách.
- `upsertVideoHistory`: đưa video mới lên đầu danh sách.

## State và refs đặc biệt

### `activeVideoIdRef`

Ref này luôn được cập nhật trước hoặc cùng với `activeVideoId` khi người dùng chuyển video. Nó được dùng trong các Promise async để kiểm tra xem kết quả hiện tại có còn thuộc video đang mở hay không.

Ví dụ:

```ts
if (activeVideoIdRef.current === video.id) {
    // Chỉ cập nhật UI của video đang active
}
```

Nhờ vậy kết quả phân tích hoặc metadata của video cũ không ghi đè giao diện video mới.

### `metadataAbortRef`

Dùng `AbortController` để hủy request `fetchProcessedMetadataApi` khi người dùng chuyển sang video khác hoặc về chat mới.

## `visibleMessages`

`visibleMessages` là kết quả `useMemo` từ `messages` và `chatMessagesByVideoId`.

Khi có `activeVideoId`, component ghép UI theo thứ tự:

1. Video card.
2. Câu hỏi user đầu tiên trong lịch sử chat.
3. Các message UI khác.
4. Kết quả phân tích.
5. Các message chat còn lại.
6. Loading chat của video đang active.

Lý do ghép như vậy là `messages` quản lý state UI tạm thời, trong khi `chatMessagesByVideoId` quản lý lịch sử chat đã lưu. Việc này tránh trùng dữ liệu loading và giữ thứ tự hợp lý.

Nếu không có `activeVideoId`, `visibleMessages` chính là `messages`.

## Các hàm chính

## `appendChatMessage`

```ts
const appendChatMessage = useCallback((videoId, message) => {
    persistChatMessage(videoId, message);
    setChatMessagesByVideoId((prev) => ({
        ...prev,
        [videoId]: [...(prev[videoId] ?? []), message]
            .slice(-MAX_STORED_CHAT_MESSAGES),
    }));
}, []);
```

Hàm thực hiện hai việc:

- Lưu tin nhắn vào `localStorage`.
- Cập nhật danh sách tin nhắn trong state.

Danh sách tối đa 100 tin nhắn cho mỗi video.

## `runAnalysis`

Nhận `VideoMetadata` và `AnalysisOptions`.

Luồng:

1. Thêm video ID vào `analyzingVideoIds`.
2. Nếu đang active, thêm/bật lại message `processing`.
3. Gọi `POST /api/videos/{videoId}/analyze`.
4. Khi thành công, thay processing bằng message `result` chứa `VideoAnalysisResult`.
5. Tải lại danh sách video.
6. Khi thất bại, thay bằng message text mô tả lỗi.
7. Luôn xóa video khỏi `analyzingVideoIds` trong `finally`.

`raw_json` không được gửi lên backend trong API hiện tại. Nó chỉ điều khiển cách `MessageBubble` hiển thị kết quả.

## `handleSendChat`

Đây là hàm điều phối luồng chính khi người dùng gửi form hoặc chọn suggested prompt.

Điều kiện đầu:

```ts
if (!question || (!activeVideoId && !attachedFile) || isSendingChat) return;
```

Luồng upload video mới:

1. Gọi `uploadVideoApi`.
2. Cập nhật `uploadProgress`.
3. Nhận `uploadedVideo`.
4. Xóa file đính kèm khỏi state.
5. Cập nhật `activeVideoId` và ref.
6. Load lịch sử chat đã lưu của video mới.
7. Reset `messages` thành một video card.
8. Thêm video mới vào đầu lịch sử.

Luồng tạo lịch sử RAG:

1. Lấy tối đa 8 tin nhắn gần nhất trong `chatMessagesByVideoId`.
2. Chuyển role sang định dạng RAG: `user` hoặc `model`.
3. Tạo `userMessage`.
4. Lưu và hiển thị câu hỏi.
5. Nếu vừa upload, chạy `runAnalysis`.
6. Thêm loading message cho chat RAG.
7. Gọi `chatWithVideoApi`.
8. Lưu câu trả lời hoặc tin nhắn lỗi.
9. Xóa loading message.

Lịch sử RAG gửi lên backend:

```ts
const history: ChatTurn[] = previousMessages
    .slice(-8)
    .map((message) => ({
        role: message.role === "user" ? "user" : "model",
        content: message.text,
    }));
```

Sau khi upload và phân tích thành công, component chuyển sang route `/[video_id]` bằng `router.push`.

## `handleVideoFileChange`

Nhận file từ input ẩn trong `ChatComposer`.

- Bỏ giá trị của input để có thể chọn lại cùng một file.
- Xác thực bằng `getVideoFileValidationError`.
- Nếu hợp lệ, lưu vào `selectedVideoFile`.
- Nếu không hợp lệ, xóa attachment và đặt `attachmentError`.

## `handleNewChat`

Thực hiện reset phiên:

- Hủy request metadata đang chạy.
- Chuyển route `/`.
- Xóa active video.
- Xóa câu hỏi và attachment.
- Reset message về `WELCOME_MESSAGE`.

## `handleSelectVideoFromHistory`

Luồng mở một video có trong sidebar:

1. Hủy request metadata của video trước.
2. Tạo `AbortController` mới.
3. Cập nhật active video và xóa attachment.
4. Load chat text đã lưu.
5. Hiển thị video card và loading kết quả.
6. Gọi `/api/videos/{videoId}/processed/metadata`.
7. Nếu thành công:
   - Lưu `cultural_insight` nếu có.
   - Ghép dữ liệu `objects` và `object` thành một `VideoAnalysisResult`.
   - Thay loading bằng message `result`.
8. Nếu lỗi `NOT_ANALYZED`, hiển thị hướng dẫn và upload-zone.
9. Với lỗi khác, hiển thị thông báo lỗi.

Request đã bị hủy hoặc không còn thuộc video đang active sẽ bị bỏ qua.

## Khởi tạo theo route

`useEffect` theo dõi `initialVideoId`, danh sách history và trạng thái đã load history.

Khi prop ID khớp một video trong lịch sử:

- Gọi `handleSelectVideoFromHistory(video)`.

Khi prop ID không tồn tại trong history:

- Gắn active ID.
- Hiển thị thông báo “Không tìm thấy video trong lịch sử.”

Ref `initializedVideoIdRef` ngăn effect gọi lại cùng một video khi các state phụ thay đổi.

## Luồng dữ liệu tổng quát

### Chat mới có đính kèm video

```text
Chọn video
  -> handleVideoFileChange
  -> selectedVideoFile
Nhập câu hỏi và Gửi
  -> handleSendChat
  -> uploadVideoApi
  -> activeVideoId
  -> runAnalysis
  -> analyzeVideoApi
  -> chatWithVideoApi
  -> appendChatMessage
  -> router.push('/video-id')
```

### Chat tiếp tục với video đã chọn

```text
Chọn video trong sidebar
  -> router.push('/video-id')
  -> initialVideoId
  -> handleSelectVideoFromHistory
  -> fetchProcessedMetadataApi
  -> hiển thị kết quả phân tích
Nhập câu hỏi
  -> handleSendChat
  -> history 8 message gần nhất
  -> chatWithVideoApi
  -> appendChatMessage
```

## Các API được sử dụng

Tất cả hàm nằm trong [`api.ts`](../../lib/api.ts).

| Hàm | API |
| --- | --- |
| `uploadVideoApi` | `POST /api/videos/upload` |
| `analyzeVideoApi` | `POST /api/videos/{id}/analyze` |
| `fetchProcessedMetadataApi` | `GET /api/videos/{id}/processed/metadata` |
| `chatWithVideoApi` | `POST /api/videos/{id}/chat` |
| `fetchVideosApi` | `GET /api/videos` |

`API_BASE_URL` mặc định là `http://localhost:8000` hoặc lấy từ `NEXT_PUBLIC_API_URL`.

## Xử lý loading và lỗi

- Upload: `isUploadingVideo`, `uploadProgress`, `attachmentError`.
- Phân tích: `analyzingVideoIds`, message `processing`.
- Chat RAG: `isSendingChat`, message `chat-loading-*`.
- Video chưa phân tích: message text + type `upload-zone`.
- Upload thất bại: đặt `attachmentError`.
- Chat thất bại: lưu một assistant message lỗi vào lịch sử.
- Request metadata cũ: bỏ qua bằng `AbortController` và kiểm tra active ID.

## Các điểm cần lưu ý khi sửa code

1. Luôn cập nhật cả `activeVideoId` và `activeVideoIdRef` khi đổi video.
2. Khi thêm loại message mới, cần cập nhật union `ConversationMessageDto` trong [`interface.ts`](../../lib/interface.ts).
3. Khi sửa cấu trúc tin nhắn lưu local, đồng thời cập nhật validator trong [`chat-storage.ts`](../../lib/chat-storage.ts).
4. `visibleMessages` lọc message loading chat theo `videoId`; không bỏ điều kiện này để tránh loading của video cũ xuất hiện.
5. Giới hạn lịch sử RAG là 100 tin nhắn trong storage và 8 tin nhắn gần nhất trong request RAG.
6. Nếu thay đổi tên route, cập nhật cả `router.push` và hai route Next.js.
7. Các Promise async cần kiểm tra active video để tránh race condition.
8. `raw_json` là tùy chọn giao diện, không phải tham số backend hiện tại.

## Tóm tắt trách nhiệm

`ChatWorkspace` là orchestrator của toàn bộ màn hình chat:

- Điều phối history và navigation.
- Quản lý upload và attachment.
- Chạy phân tích AI.
- Quản lý message UI.
- Tích hợp RAG Chat với lịch sử tối đa 8 turns.
- Phát metadata và insights cho `MessageBubble`.
