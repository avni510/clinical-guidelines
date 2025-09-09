import base64
import logging
from typing import Optional
from pdf2image import convert_from_path
from io import BytesIO
from PIL import Image
from PyPDF2 import PdfReader

class DocumentProcessor:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def convert_image_to_base64(self, image_path: str) -> str:
        """Convert JPEG image file to base64 encoded data URL string
        
        Args:
            image_path: Path to JPEG image file
            
        Returns:
            Base64 encoded JPEG image data URL string
        """
        # Check if the file is JPEG
        if not image_path.lower().endswith(('.jpg', '.jpeg')):
            raise ValueError(f"Only JPEG files are supported, got: {image_path}")
        
        with open(image_path, "rb") as image_file:
            image_data = base64.b64encode(image_file.read()).decode('utf-8')
            
        return f"data:image/jpeg;base64,{image_data}"

    def convert_pdf_to_base64(self, file_path: str, start_page: Optional[int] = None, end_page: Optional[int] = None) -> str:
        """Convert PDF pages to combined base64 encoded image string
        
        Args:
            file_path: Path to PDF file
            start_page: Starting page number (1-based indexing), optional
            end_page: Ending page number (1-based indexing), optional
        
        Returns:
            Base64 encoded image data URL string
        """
        # Check if the file_path ends with .pdf
        if not file_path.lower().endswith('.pdf'):
            raise ValueError(f"File must be a PDF: {file_path}")
        
        # Convert PDF to images with optional page range
        if start_page is not None and end_page is not None:
            images = convert_from_path(file_path, dpi=200, first_page=start_page, last_page=end_page)
            self.logger.info(f"Converting PDF pages {start_page}-{end_page}")
        else:
            images = convert_from_path(file_path, dpi=200)

        if len(images) == 1:
            combined_img = images[0]
        else:
            # Calculate dimensions
            total_height = sum(img.height for img in images)
            max_width = max(img.width for img in images)

            # Create combined image
            combined_img = Image.new('RGB', (max_width, total_height), 'white')
            y_offset = 0
            for img in images:
                combined_img.paste(img, (0, y_offset))
                y_offset += img.height

        # Save with high quality for readability
        buffer = BytesIO()
        combined_img.save(buffer, format='JPEG', quality=95)
        image_path = file_path.rsplit('.', 1)[0] + '.jpg'
        combined_img.save(image_path, format='JPEG', quality=95)
        image_data = base64.b64encode(buffer.getvalue()).decode('utf-8')
        return f"data:image/jpeg;base64,{image_data}"

    def get_total_pdf_pages(self, pdf_path: str) -> int:
        """Get the total number of pages in a PDF file
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Total number of pages in the PDF
        """
        try:
            reader = PdfReader(pdf_path)
            return len(reader.pages)
        except Exception as e:
            self.logger.error(f"Could not get page count for {pdf_path}: {e}")
            return 1
