import pandas as pd
from googleapiclient.discovery import build

API_KEY = "YOUR_API_KEY" #Api key obtenida de Google Cloud Console
VIDEO_ID = "FdZ8LKiJBhQ"  #Solo debemos incluir el ID del video, no la URL completa https://www.youtube.com/watch?v=FdZ8LKiJBhQ -> FdZ8LKiJBhQ
MAX_COMMENTS = 5000  #Limites de comentarios a extraer, se pueden ajustar según las necesidades del proyecto

youtube = build("youtube", "v3", developerKey=API_KEY)

rows = []
next_page_token = None

while len(rows) < MAX_COMMENTS:
    request = youtube.commentThreads().list(
        part="snippet",
        videoId=VIDEO_ID,
        maxResults=100,
        pageToken=next_page_token,
        textFormat="plainText"
    )
    response = request.execute()

#Se añaden los comentarios a la lista de filas, extrayendo el texto, número de likes y fecha de publicación, se puede ajustar según las necesidades del proyecto
    for item in response.get("items", []):
        top = item["snippet"]["topLevelComment"]["snippet"]
        rows.append({
            "video_id": VIDEO_ID,
            "comment_id": item["snippet"]["topLevelComment"]["id"],
            "comment_text": top.get("textDisplay", ""),
            "like_count": top.get("likeCount", 0),
            "published_at": top.get("publishedAt", "")
        })

        if len(rows) >= MAX_COMMENTS:
            break

    next_page_token = response.get("nextPageToken")
    if not next_page_token:
        break

df = pd.DataFrame(rows)
df.to_csv("youtube_comments.csv", index=False, encoding="utf-8") #El nombre se puede ajustar según las necesidades del proyecto

print(f"Listo: {len(df)} comentarios guardados.")