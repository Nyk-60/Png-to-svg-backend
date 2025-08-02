import os
import io
import base64
import numpy as np
from PIL import Image
import cv2
from flask import Blueprint, request, jsonify, current_app
from flask_cors import cross_origin
from sklearn.cluster import KMeans
from skimage import measure
import json

image_converter_bp = Blueprint('image_converter', __name__)

def extract_dominant_colors(image_array, n_colors=8):
    """Görüntüden dominant renkleri çıkarır"""
    # Görüntüyü 2D array'e dönüştür
    pixels = image_array.reshape(-1, 3)
    
    # K-means clustering ile renkleri grupla
    kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
    kmeans.fit(pixels)
    
    # Dominant renkleri al
    colors = kmeans.cluster_centers_.astype(int)
    
    # Her rengin kullanım oranını hesapla
    labels = kmeans.labels_
    counts = np.bincount(labels)
    percentages = counts / len(labels) * 100
    
    # Renkleri oranlarına göre sırala
    sorted_indices = np.argsort(percentages)[::-1]
    sorted_colors = colors[sorted_indices]
    sorted_percentages = percentages[sorted_indices]
    
    return sorted_colors.tolist(), sorted_percentages.tolist()

def reduce_colors(image_array, colors, simplify=0):
    """Görüntüyü belirtilen renklere indirger"""
    h, w, c = image_array.shape
    pixels = image_array.reshape(-1, 3)
    
    # Her piksel için en yakın rengi bul
    reduced_pixels = np.zeros_like(pixels)
    for i, pixel in enumerate(pixels):
        distances = [np.linalg.norm(pixel - color) for color in colors]
        closest_color_idx = np.argmin(distances)
        reduced_pixels[i] = colors[closest_color_idx]
    
    reduced_image = reduced_pixels.reshape(h, w, c)
    
    # Basitleştirme uygula (blur)
    if simplify > 0:
        kernel_size = max(1, simplify * 2 + 1)
        reduced_image = cv2.medianBlur(reduced_image.astype(np.uint8), kernel_size)
    
    return reduced_image

def create_svg_path(binary_mask, color, scale_factor=1.0):
    """Binary mask'ten SVG path oluşturur"""
    # Konturları bul
    contours = measure.find_contours(binary_mask, 0.5)
    
    paths = []
    for contour in contours:
        if len(contour) < 3:  # Çok küçük konturları atla
            continue
            
        # Kontur noktalarını SVG path formatına dönüştür
        path_data = f"M {contour[0][1] * scale_factor:.1f} {contour[0][0] * scale_factor:.1f}"
        
        for point in contour[1:]:
            path_data += f" L {point[1] * scale_factor:.1f} {point[0] * scale_factor:.1f}"
        
        path_data += " Z"
        paths.append(path_data)
    
    if not paths:
        return ""
    
    # SVG path elementi oluştur
    color_hex = f"#{color[0]:02x}{color[1]:02x}{color[2]:02x}"
    svg_path = f'<path d="{" ".join(paths)}" fill="{color_hex}" />'
    
    return svg_path

def create_layered_svg_for_cutting(svg_content, colors, width, height):
    """Kesim makineleri için katmanlı SVG oluşturur"""
    # Her renk için ayrı SVG katmanı oluştur
    layered_svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{width + 50}" height="{height + 50}" viewBox="-25 -25 {width + 50} {height + 50}">
'''
    
    for i, color in enumerate(colors):
        color_hex = f"#{color[0]:02x}{color[1]:02x}{color[2]:02x}"
        
        # Kayıt işaretleri ekle
        registration_marks = f'''
    <!-- Registration marks for color {i+1} -->
    <rect x="-25" y="0" width="20" height="20" fill="{color_hex}" stroke="black" stroke-width="0.5"/>
    <rect x="{width + 5}" y="0" width="20" height="20" fill="{color_hex}" stroke="black" stroke-width="0.5"/>
    <rect x="-25" y="{height}" width="20" height="20" fill="{color_hex}" stroke="black" stroke-width="0.5"/>
    <rect x="{width + 5}" y="{height}" width="20" height="20" fill="{color_hex}" stroke="black" stroke-width="0.5"/>
    
    <!-- Layer {i+1}: {color_hex} -->
    <g id="layer_{i+1}" fill="{color_hex}">
'''
        
        layered_svg += registration_marks
        
        # Bu renge ait path'leri ekle
        # (Bu kısım ana SVG'den ilgili renk path'lerini çıkaracak)
        layered_svg += f'        <!-- Paths for {color_hex} will be inserted here -->\n'
        layered_svg += '    </g>\n'
    
    layered_svg += '</svg>'
    
    return layered_svg

@image_converter_bp.route('/api/convert-png-to-svg', methods=['POST'])
@cross_origin()
def convert_png_to_svg():
    """PNG/JPG'yi SVG'ye dönüştürür"""
    try:
        # Dosyayı al
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Parametreleri al
        colors_count = int(request.form.get('colors', 8))
        simplify = int(request.form.get('simplify', 0))
        
        # Görüntüyü yükle
        image = Image.open(file.stream).convert('RGB')
        image_array = np.array(image)
        
        # Dominant renkleri çıkar
        dominant_colors, percentages = extract_dominant_colors(image_array, colors_count)
        
        # Renkleri azalt
        reduced_image = reduce_colors(image_array, dominant_colors, simplify)
        
        # SVG oluştur
        height, width = reduced_image.shape[:2]
        scale_factor = min(400 / width, 400 / height)  # Maksimum 400px genişlik
        
        svg_width = int(width * scale_factor)
        svg_height = int(height * scale_factor)
        
        svg_content = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{svg_width}" height="{svg_height}" viewBox="0 0 {svg_width} {svg_height}">
<g id="svgg">
'''
        
        # Her renk için path oluştur
        for i, color in enumerate(dominant_colors):
            # Bu renge ait pikselleri bul
            mask = np.all(reduced_image == color, axis=2)
            
            if np.any(mask):
                svg_path = create_svg_path(mask, color, scale_factor)
                if svg_path:
                    svg_content += f'    {svg_path}\n'
        
        svg_content += '''</g>
</svg>'''
        
        # Kesim makineleri için katmanlı SVG
        cutting_svg = create_layered_svg_for_cutting(svg_content, dominant_colors, svg_width, svg_height)
        
        # Önizleme için küçük görüntü oluştur
        preview_image = Image.fromarray(reduced_image.astype(np.uint8))
        preview_buffer = io.BytesIO()
        preview_image.save(preview_buffer, format='PNG')
        preview_base64 = base64.b64encode(preview_buffer.getvalue()).decode()
        
        return jsonify({
            'success': True,
            'svg': svg_content,
            'cutting_svg': cutting_svg,
            'colors': dominant_colors,
            'percentages': percentages,
            'preview': f'data:image/png;base64,{preview_base64}',
            'width': svg_width,
            'height': svg_height
        })
        
    except Exception as e:
        current_app.logger.error(f"Error converting PNG to SVG: {str(e)}")
        return jsonify({'error': f'Conversion failed: {str(e)}'}), 500

@image_converter_bp.route('/api/convert-svg-to-png', methods=['POST'])
@cross_origin()
def convert_svg_to_png():
    """SVG'yi PNG'ye dönüştürür"""
    try:
        data = request.get_json()
        
        if not data or 'svg' not in data:
            return jsonify({'error': 'No SVG data provided'}), 400
        
        svg_content = data['svg']
        width = data.get('width', 400)
        height = data.get('height', 400)
        
        # SVG'yi PNG'ye dönüştürmek için cairosvg kullanılabilir
        # Şimdilik basit bir placeholder döndürüyoruz
        
        # Placeholder PNG oluştur
        placeholder_image = Image.new('RGB', (width, height), (255, 255, 255))
        buffer = io.BytesIO()
        placeholder_image.save(buffer, format='PNG')
        png_base64 = base64.b64encode(buffer.getvalue()).decode()
        
        return jsonify({
            'success': True,
            'png': f'data:image/png;base64,{png_base64}',
            'width': width,
            'height': height
        })
        
    except Exception as e:
        current_app.logger.error(f"Error converting SVG to PNG: {str(e)}")
        return jsonify({'error': f'Conversion failed: {str(e)}'}), 500

@image_converter_bp.route('/api/extract-colors', methods=['POST'])
@cross_origin()
def extract_colors():
    """Görüntüden renkleri çıkarır"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        colors_count = int(request.form.get('colors', 8))
        
        # Görüntüyü yükle
        image = Image.open(file.stream).convert('RGB')
        image_array = np.array(image)
        
        # Dominant renkleri çıkar
        colors, percentages = extract_dominant_colors(image_array, colors_count)
        
        return jsonify({
            'success': True,
            'colors': colors,
            'percentages': percentages
        })
        
    except Exception as e:
        current_app.logger.error(f"Error extracting colors: {str(e)}")
        return jsonify({'error': f'Color extraction failed: {str(e)}'}), 500

