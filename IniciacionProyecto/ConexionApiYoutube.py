#El codigo a continuacion puede ser usado para comprobar si se incluyo correctamente Youtube Api V3 desde la google cloud console
#Y tambien para verificar que se pueden obtener los datos del video, como el titulo, descripcion, numero de vistas, likes, etc. Esto es importante para asegurarnos de que la conexion con la API esta funcionando correctamente antes de intentar extraer los comentarios.

from googleapiclient.discovery import build

API_KEY = "YOUR_API_KEY"
VIDEO_ID = "FdZ8LKiJBhQ"

youtube = build("youtube", "v3", developerKey=API_KEY)

request = youtube.videos().list(part="snippet,statistics", id=VIDEO_ID)
response = request.execute()

print(response)